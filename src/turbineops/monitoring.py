"""Small, transparent data-quality and population-stability utilities."""

import numpy as np
import pandas as pd


def calculate_psi(expected_counts, actual_counts, epsilon: float = 1e-6) -> float:
    """Calculate Population Stability Index from aligned histogram counts."""
    expected = np.asarray(expected_counts, dtype=float)
    actual = np.asarray(actual_counts, dtype=float)
    if expected.shape != actual.shape or expected.size == 0:
        raise ValueError("Expected and actual histograms must have the same non-empty shape.")

    expected_pct = expected / max(expected.sum(), 1.0)
    actual_pct = actual / max(actual.sum(), 1.0)
    expected_pct = np.clip(expected_pct, epsilon, None)
    actual_pct = np.clip(actual_pct, epsilon, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def build_drift_reference(training_data: pd.DataFrame, features: list[str]) -> dict:
    """Create fixed bins from training data for repeatable drift comparisons."""
    reference = {}
    for feature in features:
        values = training_data[feature].to_numpy(dtype=float)
        edges = np.histogram_bin_edges(values, bins=10)
        # Infinite outer edges ensure future out-of-range values are counted.
        edges = edges.astype(float)
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(values, bins=edges)
        reference[feature] = {"edges": edges.tolist(), "counts": counts.tolist()}
    return reference


def compare_drift(reference: dict, current_data: pd.DataFrame) -> dict:
    """Return PSI per feature. A minimum of 30 records avoids tiny-batch noise."""
    if len(current_data) < 30:
        raise ValueError("At least 30 observations are required for a drift comparison.")

    results = {}
    for feature, saved in reference.items():
        if feature not in current_data.columns:
            raise ValueError(f"Missing feature in drift batch: {feature}")
        values = pd.to_numeric(current_data[feature], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Feature {feature} has missing or non-finite values.")
        edges = np.asarray(saved["edges"], dtype=float)
        actual_counts, _ = np.histogram(values, bins=edges)
        psi = calculate_psi(saved["counts"], actual_counts)
        if psi < 0.10:
            status = "low"
        elif psi < 0.25:
            status = "moderate"
        else:
            status = "high"
        results[feature] = {"psi": round(psi, 5), "status": status}

    overall = max((item["psi"] for item in results.values()), default=0.0)
    return {
        "observations": int(len(current_data)),
        "features": results,
        "maximum_feature_psi": round(overall, 5),
        "note": "PSI is a screening signal, not proof that model accuracy has degraded.",
    }
