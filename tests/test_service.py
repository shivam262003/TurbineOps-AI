import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd

from turbineops.config import SENSOR_FEATURES, TARGETS
from turbineops.service import explain_local_prediction, make_prediction


def make_test_bundle():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(80, len(SENSOR_FEATURES))), columns=SENSOR_FEATURES)
    bundle = {
        "model_version": "test",
        "regressors": {},
        "high_emission_classifiers": {},
        "high_emission_thresholds": {"CO": 2.0, "NOX": 2.0},
        "calibration_radius": {target: 0.5 for target in TARGETS},
        "feature_reference_ranges": {
            feature: {"lower_1pct": -4.0, "upper_99pct": 4.0, "median": 0.0}
            for feature in SENSOR_FEATURES
        },
        "feature_importance": {target: [{"feature": SENSOR_FEATURES[0], "importance": 1.0}] for target in TARGETS},
    }
    for target in TARGETS:
        y = X["AT"].to_numpy() + 3.0
        model = ExtraTreesRegressor(n_estimators=10, random_state=4).fit(X, y)
        bundle["regressors"][target] = model
    labels = (X["AT"] > 0).astype(int)
    classifier = RandomForestClassifier(n_estimators=10, random_state=4).fit(X, labels)
    bundle["high_emission_classifiers"] = {"CO": classifier, "NOX": classifier}
    bundle["anomaly_model"] = Pipeline([
        ("scale", StandardScaler()),
        ("detector", IsolationForest(contamination=0.05, random_state=4)),
    ]).fit(X)
    return bundle


def test_prediction_shape_and_limitations():
    bundle = make_test_bundle()
    values = {feature: 0.0 for feature in SENSOR_FEATURES}
    result = make_prediction(bundle, values)
    assert set(result["predictions"]) == set(TARGETS)
    assert "not a regulatory compliance decision" in result["limitations"][1]
    assert "is_unusual" in result["anomaly"]


def test_local_explanation_is_explicitly_not_causal():
    bundle = make_test_bundle()
    values = {feature: 0.0 for feature in SENSOR_FEATURES}
    result = explain_local_prediction(bundle, "TEY", values)
    assert len(result["feature_sensitivities"]) == len(SENSOR_FEATURES)
    assert "not SHAP" in result["warning"]
