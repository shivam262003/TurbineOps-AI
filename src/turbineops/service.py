"""Prediction and explanation logic shared by the API and tests."""

import numpy as np
import pandas as pd

from turbineops.config import SENSOR_FEATURES, TARGET_INFO, TARGETS


def make_prediction(bundle: dict, sensor_values: dict) -> dict:
    """Run the trained models and return clearly labelled estimates."""
    frame = pd.DataFrame([{feature: float(sensor_values[feature]) for feature in SENSOR_FEATURES}])
    result = {
        "model_version": bundle["model_version"],
        "predictions": {},
        "anomaly": {},
        "input_warnings": [],
        "limitations": [
            "These are estimates from historical public data, not live turbine measurements.",
            "High-emission risk is relative to this dataset, not a regulatory compliance decision.",
            "Anomaly detection identifies unusual sensor patterns; it does not predict equipment failure.",
        ],
    }

    for feature in SENSOR_FEATURES:
        bounds = bundle["feature_reference_ranges"][feature]
        value = float(sensor_values[feature])
        if value < bounds["lower_1pct"] or value > bounds["upper_99pct"]:
            result["input_warnings"].append(
                f"{feature} is outside the training 1st–99th percentile reference range."
            )

    for target in TARGETS:
        raw_prediction = float(bundle["regressors"][target].predict(frame)[0])
        prediction = max(0.0, raw_prediction)
        radius = float(bundle["calibration_radius"][target])
        item = {
            "label": TARGET_INFO[target]["label"],
            "value": prediction,
            "unit": TARGET_INFO[target]["unit"],
            "interval_90": {
                "lower": max(0.0, prediction - radius),
                "upper": prediction + radius,
                "calibration_method": "2014 absolute-residual calibration; empirical coverage may change under drift.",
            },
        }
        if target in bundle["high_emission_classifiers"]:
            classifier = bundle["high_emission_classifiers"][target]
            risk_probability = float(classifier.predict_proba(frame)[0, 1])
            threshold = float(bundle["high_emission_thresholds"][target])
            item["high_emission_risk"] = {
                "probability": risk_probability,
                "dataset_relative_threshold": threshold,
                "flag": risk_probability >= 0.5,
                "explanation": "Probability of exceeding the training-period 95th percentile, not a legal limit.",
            }
        result["predictions"][target] = item

    anomaly_label = int(bundle["anomaly_model"].predict(frame)[0])
    anomaly_score = float(-bundle["anomaly_model"].decision_function(frame)[0])
    result["anomaly"] = {
        "is_unusual": anomaly_label == -1,
        "score": anomaly_score,
        "interpretation": "Higher scores indicate a more unusual sensor combination.",
        "not_a_failure_prediction": True,
    }
    return result


def explain_local_prediction(bundle: dict, target: str, sensor_values: dict) -> dict:
    """Provide a one-feature-at-a-time sensitivity check, not a causal explanation."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target}. Choose one of {TARGETS}.")

    model = bundle["regressors"][target]
    current = {feature: float(sensor_values[feature]) for feature in SENSOR_FEATURES}
    baseline = dict(current)
    for feature in SENSOR_FEATURES:
        baseline[feature] = bundle["feature_reference_ranges"][feature]["median"]

    current_frame = pd.DataFrame([current])
    baseline_frame = pd.DataFrame([baseline])
    current_prediction = float(model.predict(current_frame)[0])
    baseline_prediction = float(model.predict(baseline_frame)[0])

    changes = []
    for feature in SENSOR_FEATURES:
        modified = dict(current)
        modified[feature] = baseline[feature]
        modified_prediction = float(model.predict(pd.DataFrame([modified]))[0])
        changes.append({
            "feature": feature,
            "current_value": current[feature],
            "training_median": baseline[feature],
            "prediction_change_when_reset_to_median": current_prediction - modified_prediction,
        })
    changes.sort(
        key=lambda item: abs(item["prediction_change_when_reset_to_median"]), reverse=True
    )
    return {
        "target": target,
        "prediction_at_current_inputs": current_prediction,
        "prediction_at_training_medians": baseline_prediction,
        "feature_sensitivities": changes,
        "method": "One-feature-at-a-time sensitivity analysis",
        "warning": "This is not SHAP and does not prove causation. Correlated sensors can affect the result.",
        "global_permutation_importance": bundle["feature_importance"][target],
    }



def explain_shap_prediction(bundle: dict, target: str, sensor_values: dict) -> dict:
    """Return SHAP attributions when the optional `explain` extra is installed."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target}. Choose one of {TARGETS}.")

    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            'SHAP is optional. Install it with `pip install -e ".[explain]"`. '
        ) from exc

    background = bundle["explanation_background"][SENSOR_FEATURES]
    observation = pd.DataFrame(
        [{feature: float(sensor_values[feature]) for feature in SENSOR_FEATURES}],
        columns=SENSOR_FEATURES,
    )
    model = bundle["regressors"][target]
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(
        model.predict,
        masker=masker,
        algorithm="permutation",
        feature_names=SENSOR_FEATURES,
    )
    explanation = explainer(observation, max_evals=2 * len(SENSOR_FEATURES) + 1)
    values = explanation.values[0]
    base_value = float(explanation.base_values[0])
    contributions = [
        {"feature": feature, "shap_value": float(value)}
        for feature, value in zip(SENSOR_FEATURES, values)
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

    return {
        "target": target,
        "base_value": base_value,
        "model_output": float(explanation.base_values[0] + values.sum()),
        "feature_attributions": contributions,
        "method": "SHAP permutation explainer",
        "warning": "SHAP explains this model's prediction; it does not prove physical causation.",
    }
