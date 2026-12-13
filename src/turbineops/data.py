"""Dataset loading and validation. No exact timestamps are manufactured."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from turbineops.config import SENSOR_FEATURES, TARGETS, YEARS

DATA_COLUMNS = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP", "CO", "NOX"]
REQUIRED_COLUMNS = SENSOR_FEATURES + TARGETS


class DataValidationError(ValueError):
    """Raised when a dataset does not match the expected UCI data structure."""


def _read_year_file(path: Path, year: int) -> pd.DataFrame:
    """Read one yearly CSV, handling both headered and headerless copies."""
    try:
        frame = pd.read_csv(path, sep=None, engine="python")
    except Exception as exc:  # pragma: no cover - defensive path for malformed CSVs
        raise DataValidationError(f"Could not read {path.name}: {exc}") from exc

    frame.columns = [str(column).strip().upper() for column in frame.columns]
    aliases = {"NOX": "NOX", "NOₓ": "NOX"}
    frame = frame.rename(columns=aliases)

    if not set(DATA_COLUMNS).issubset(frame.columns):
        # UCI annual files are sometimes mirrored without a header row.
        frame = pd.read_csv(path, header=None, sep=None, engine="python")
        if frame.shape[1] == len(DATA_COLUMNS):
            frame.columns = DATA_COLUMNS
        elif frame.shape[1] == len(DATA_COLUMNS) + 1:
            frame.columns = ["YEAR"] + DATA_COLUMNS
        else:
            raise DataValidationError(
                f"{path.name} has {frame.shape[1]} columns; expected {len(DATA_COLUMNS)}."
            )

    if "YEAR" in frame.columns:
        frame = frame.drop(columns=["YEAR"])

    missing = sorted(set(DATA_COLUMNS) - set(frame.columns))
    if missing:
        raise DataValidationError(f"{path.name} is missing columns: {missing}")

    frame = frame[DATA_COLUMNS].copy()
    for column in DATA_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["year"] = year
    frame["observation_index"] = np.arange(len(frame), dtype=int)
    return frame


def load_dataset(data_dir: Path | str) -> pd.DataFrame:
    """Load gt_2011.csv ... gt_2015.csv and add year/order metadata."""
    data_dir = Path(data_dir)
    yearly_frames = []

    for year in YEARS:
        path = data_dir / f"gt_{year}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python scripts/download_data.py` first."
            )
        yearly_frames.append(_read_year_file(path, year))

    data = pd.concat(yearly_frames, ignore_index=True)
    validate_dataset(data)
    return data.sort_values(["year", "observation_index"]).reset_index(drop=True)


def validate_dataset(data: pd.DataFrame) -> None:
    """Validate schema, types, finite values and allowed year labels."""
    missing = sorted(set(REQUIRED_COLUMNS + ["year"]) - set(data.columns))
    if missing:
        raise DataValidationError(f"Dataset is missing required columns: {missing}")

    numeric_columns = REQUIRED_COLUMNS + ["year"]
    for column in numeric_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any():
            raise DataValidationError(f"Column {column} contains missing or non-numeric values.")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise DataValidationError(f"Column {column} contains infinite values.")

    observed_years = set(data["year"].astype(int).unique())
    unexpected = observed_years - set(YEARS)
    if unexpected:
        raise DataValidationError(f"Unexpected year values: {sorted(unexpected)}")

    if data.empty:
        raise DataValidationError("The dataset is empty.")
