"""Central settings and feature definitions used by the whole application."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data" / "raw"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))
BUNDLE_PATH = ARTIFACT_DIR / "turbineops_bundle.joblib"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'turbineops.db'}")

# The same eight inputs are deliberately used by each model. This makes the
# inference API consistent and avoids feeding one model's target into another.
SENSOR_FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "CDP"]
TARGETS = ["TEY", "CO", "NOX"]
YEARS = [2011, 2012, 2013, 2014, 2015]

FEATURE_INFO = {
    "AT": {"label": "Ambient temperature", "unit": "°C", "default": 17.71},
    "AP": {"label": "Ambient pressure", "unit": "mbar", "default": 1013.07},
    "AH": {"label": "Ambient humidity", "unit": "%", "default": 77.87},
    "AFDP": {"label": "Air-filter differential pressure", "unit": "mbar", "default": 3.93},
    "GTEP": {"label": "Gas-turbine exhaust pressure", "unit": "mbar", "default": 25.56},
    "TIT": {"label": "Turbine inlet temperature", "unit": "°C", "default": 1081.43},
    "TAT": {"label": "Turbine after temperature", "unit": "°C", "default": 546.16},
    "CDP": {"label": "Compressor discharge pressure", "unit": "bar", "default": 12.06},
}

TARGET_INFO = {
    "TEY": {"label": "Turbine energy yield", "unit": "MWh"},
    "CO": {"label": "Carbon monoxide", "unit": "mg/m³"},
    "NOX": {"label": "Nitrogen oxides", "unit": "mg/m³"},
}
