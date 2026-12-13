import pandas as pd
import pytest

from turbineops.monitoring import build_drift_reference, calculate_psi, compare_drift


def test_psi_is_zero_for_same_histogram():
    assert calculate_psi([10, 20, 30], [10, 20, 30]) == pytest.approx(0.0)


def test_drift_requires_at_least_thirty_rows():
    reference = {"AT": {"edges": [-float("inf"), 0.0, float("inf")], "counts": [10, 20]}}
    with pytest.raises(ValueError, match="30 observations"):
        compare_drift(reference, pd.DataFrame({"AT": [1.0] * 10}))


def test_drift_reference_and_comparison():
    frame = pd.DataFrame({"AT": list(range(100))})
    reference = build_drift_reference(frame, ["AT"])
    result = compare_drift(reference, frame)
    assert result["observations"] == 100
    assert result["features"]["AT"]["psi"] == pytest.approx(0.0, abs=1e-8)
