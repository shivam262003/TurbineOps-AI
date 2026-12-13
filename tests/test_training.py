import numpy as np
import pandas as pd

from turbineops.config import SENSOR_FEATURES
from turbineops.modeling import train_models


def make_small_dataset():
    rng = np.random.default_rng(22)
    yearly = []
    for year in range(2011, 2016):
        rows = 90
        frame = pd.DataFrame(rng.normal(size=(rows, len(SENSOR_FEATURES))), columns=SENSOR_FEATURES)
        noise = rng.normal(0, 0.2, rows)
        frame["TEY"] = 130 + 2.0 * frame["AT"] - frame["AFDP"] + noise
        frame["CO"] = np.maximum(0.1, 2.0 + 0.8 * frame["TIT"] + noise)
        frame["NOX"] = np.maximum(1.0, 65 + 2.0 * frame["GTEP"] + noise)
        frame["year"] = year
        frame["observation_index"] = np.arange(rows)
        yearly.append(frame)
    return pd.concat(yearly, ignore_index=True)


def test_training_creates_bundle_and_future_period_metrics(tmp_path):
    bundle = train_models(make_small_dataset(), tmp_path)
    assert (tmp_path / "turbineops_bundle.joblib").exists()
    assert (tmp_path / "evaluation_report.json").exists()
    assert set(bundle["regressors"]) == {"TEY", "CO", "NOX"}
    assert bundle["data_summary"]["locked_test_year"] == 2015
    for target in ("TEY", "CO", "NOX"):
        assert bundle["metrics"][target]["mae"] >= 0
        assert "interval_coverage" in bundle["metrics"][target]
    assert set(bundle["high_emission_classifiers"]) == {"CO", "NOX"}
