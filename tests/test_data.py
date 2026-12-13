import pandas as pd
import pytest

from turbineops.config import SENSOR_FEATURES, TARGETS
from turbineops.data import DataValidationError, validate_dataset


def make_valid_frame():
    row = {feature: 1.0 for feature in SENSOR_FEATURES}
    row.update({target: 2.0 for target in TARGETS})
    row["year"] = 2011
    return pd.DataFrame([row])


def test_valid_dataset_passes():
    validate_dataset(make_valid_frame())


def test_missing_target_fails():
    frame = make_valid_frame().drop(columns=["CO"])
    with pytest.raises(DataValidationError, match="missing"):
        validate_dataset(frame)


def test_infinite_values_fail():
    frame = make_valid_frame()
    frame.loc[0, "AT"] = float("inf")
    with pytest.raises(DataValidationError, match="infinite"):
        validate_dataset(frame)
