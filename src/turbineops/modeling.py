"""Training, validation and evaluation for the three prediction targets."""

from datetime import datetime, timezone
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from turbineops.config import ARTIFACT_DIR, SENSOR_FEATURES, TARGETS
from turbineops.data import validate_dataset
from turbineops.monitoring import build_drift_reference

RANDOM_STATE = 42


def _regression_candidates():
    """Return a small, explainable candidate set that runs on a normal laptop."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median")),
                   ("scaler", StandardScaler()),
                   ("model", LinearRegression())]
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=160,
            min_samples_leaf=2,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.08,
            max_leaf_nodes=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def _regression_metrics(actual, predicted, lower=None, upper=None):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    result = {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }
    if lower is not None and upper is not None:
        result["interval_coverage"] = float(np.mean((actual >= lower) & (actual <= upper)))
        result["mean_interval_width"] = float(np.mean(upper - lower))
    return result


def _make_non_negative(target: str, predictions: np.ndarray) -> np.ndarray:
    """Concentrations and energy yield cannot be negative in this application."""
    if target in {"CO", "NOX", "TEY"}:
        return np.maximum(predictions, 0.0)
    return predictions


def _feature_importance(model, X_calibration, y_calibration):
    """Use permutation importance so the explanation works across model types."""
    result = permutation_importance(
        model,
        X_calibration,
        y_calibration,
        scoring="neg_mean_absolute_error",
        n_repeats=2,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    pairs = sorted(
        zip(SENSOR_FEATURES, result.importances_mean.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return [{"feature": name, "importance": float(value)} for name, value in pairs]


def train_models(data: pd.DataFrame, artifact_dir: Path | str = ARTIFACT_DIR) -> dict:
    """Train using 2011-2012, select on 2013, calibrate on 2014, test on 2015.

    The model is fit only on the first three years. 2014 is kept for interval
    calibration and 2015 is a locked, later-period test set.
    """
    validate_dataset(data)
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    train = data[data["year"].isin([2011, 2012])].copy()
    validation = data[data["year"] == 2013].copy()
    calibration = data[data["year"] == 2014].copy()
    test = data[data["year"] == 2015].copy()

    if min(len(train), len(validation), len(calibration), len(test)) == 0:
        raise ValueError("Training requires observations from each year 2011 through 2015.")

    X_train = train[SENSOR_FEATURES]
    X_validation = validation[SENSOR_FEATURES]
    X_fit = data[data["year"].isin([2011, 2012, 2013])][SENSOR_FEATURES]
    X_calibration = calibration[SENSOR_FEATURES]
    X_test = test[SENSOR_FEATURES]

    regressors = {}
    classifiers = {}
    calibration_quantiles = {}
    metrics = {}
    feature_importance = {}
    emission_thresholds = {}

    for target in TARGETS:
        y_train = train[target]
        y_validation = validation[target]
        candidates = _regression_candidates()
        validation_scores = {}

        for model_name, candidate in candidates.items():
            candidate.fit(X_train, y_train)
            validation_prediction = _make_non_negative(target, candidate.predict(X_validation))
            validation_scores[model_name] = float(mean_absolute_error(y_validation, validation_prediction))

        chosen_name = min(validation_scores, key=validation_scores.get)
        final_model = _regression_candidates()[chosen_name]
        fit_rows = data[data["year"].isin([2011, 2012, 2013])]
        final_model.fit(X_fit, fit_rows[target])

        calibration_prediction = _make_non_negative(
            target, final_model.predict(X_calibration)
        )
        calibration_errors = np.abs(calibration[target].to_numpy() - calibration_prediction)
        # Finite-sample 90% absolute-residual conformal-style calibration quantile.
        n_cal = len(calibration_errors)
        quantile_level = min(1.0, math.ceil((n_cal + 1) * 0.90) / n_cal)
        interval_radius = float(np.quantile(calibration_errors, quantile_level, method="higher"))

        test_prediction = _make_non_negative(target, final_model.predict(X_test))
        lower = np.maximum(0.0, test_prediction - interval_radius)
        upper = test_prediction + interval_radius
        target_metrics = _regression_metrics(test[target], test_prediction, lower, upper)
        target_metrics["selected_model"] = chosen_name
        target_metrics["validation_mae_by_model"] = validation_scores
        target_metrics["calibration_rows"] = int(n_cal)
        target_metrics["calibration_nominal_coverage"] = 0.90

        regressors[target] = final_model
        calibration_quantiles[target] = interval_radius
        metrics[target] = target_metrics
        feature_importance[target] = _feature_importance(
            final_model, X_calibration, calibration[target]
        )

        if target in {"CO", "NOX"}:
            threshold = float(np.quantile(fit_rows[target], 0.95))
            labels = (fit_rows[target].to_numpy() > threshold).astype(int)
            classifier = RandomForestClassifier(
                n_estimators=140,
                max_depth=10,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
            classifier.fit(X_fit, labels)
            probabilities = classifier.predict_proba(X_test)[:, 1]
            predicted_labels = (probabilities >= 0.5).astype(int)
            actual_labels = (test[target].to_numpy() > threshold).astype(int)
            classifiers[target] = classifier
            emission_thresholds[target] = threshold
            metrics[target]["high_emission_risk"] = {
                "training_95th_percentile_threshold": threshold,
                "test_precision": float(precision_score(actual_labels, predicted_labels, zero_division=0)),
                "test_recall": float(recall_score(actual_labels, predicted_labels, zero_division=0)),
                "test_f1": float(f1_score(actual_labels, predicted_labels, zero_division=0)),
                "test_average_precision": float(average_precision_score(actual_labels, probabilities)),
                "test_positive_rate": float(np.mean(actual_labels)),
                "meaning": "Dataset-relative top-5% risk flag; not a regulatory limit.",
            }

    anomaly_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("detector", IsolationForest(
                n_estimators=160,
                contamination=0.02,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]
    )
    anomaly_model.fit(X_fit)

    reference = build_drift_reference(X_fit, SENSOR_FEATURES)
    train_ranges = {
        feature: {
            "lower_1pct": float(X_fit[feature].quantile(0.01)),
            "upper_99pct": float(X_fit[feature].quantile(0.99)),
            "median": float(X_fit[feature].median()),
        }
        for feature in SENSOR_FEATURES
    }

    bundle = {
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "features": SENSOR_FEATURES,
        "targets": TARGETS,
        "regressors": regressors,
        "high_emission_classifiers": classifiers,
        "high_emission_thresholds": emission_thresholds,
        "anomaly_model": anomaly_model,
        "calibration_radius": calibration_quantiles,
        "feature_importance": feature_importance,
        # A small training-only background sample supports optional local SHAP explanations.
        "explanation_background": X_fit.sample(
            n=min(80, len(X_fit)), random_state=RANDOM_STATE
        ).reset_index(drop=True),
        "feature_reference_ranges": train_ranges,
        "drift_reference": reference,
        "metrics": metrics,
        "data_summary": {
            "rows": int(len(data)),
            "rows_by_year": {str(year): int((data["year"] == year).sum()) for year in sorted(data["year"].unique())},
            "fit_years": [2011, 2012, 2013],
            "model_selection_year": 2013,
            "calibration_year": 2014,
            "locked_test_year": 2015,
            "timestamp_note": "UCI provides chronological row order and year files, not exact timestamps.",
        },
    }

    bundle_path = artifact_dir / "turbineops_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    report_path = artifact_dir / "evaluation_report.json"
    import json
    report_path.write_text(json.dumps({
        "model_version": bundle["model_version"],
        "trained_at_utc": bundle["trained_at_utc"],
        "data_summary": bundle["data_summary"],
        "metrics": metrics,
    }, indent=2), encoding="utf-8")

    return bundle
