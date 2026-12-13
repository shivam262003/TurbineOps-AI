import pytest
from pydantic import ValidationError

from turbineops.schemas import SensorInput


def test_sensor_input_rejects_extra_fields():
    values = {"AT": 1, "AP": 1, "AH": 1, "AFDP": 1, "GTEP": 1, "TIT": 1, "TAT": 1, "CDP": 1, "TEY": 1}
    with pytest.raises(ValidationError):
        SensorInput(**values)


def test_sensor_input_rejects_infinite_values():
    values = {"AT": 1, "AP": 1, "AH": 1, "AFDP": 1, "GTEP": 1, "TIT": 1, "TAT": 1, "CDP": 1}
    values["AT"] = float("inf")
    with pytest.raises(ValidationError):
        SensorInput(**values)
