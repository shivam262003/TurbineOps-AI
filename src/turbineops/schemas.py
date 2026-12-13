"""Request and response schemas. Input fields reject NaN and infinite values."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SensorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    AT: float = Field(description="Ambient temperature (°C)")
    AP: float = Field(description="Ambient pressure (mbar)")
    AH: float = Field(description="Ambient humidity (%)")
    AFDP: float = Field(description="Air-filter differential pressure (mbar)")
    GTEP: float = Field(description="Gas-turbine exhaust pressure (mbar)")
    TIT: float = Field(description="Turbine inlet temperature (°C)")
    TAT: float = Field(description="Turbine after temperature (°C)")
    CDP: float = Field(description="Compressor discharge pressure (bar)")

    @field_validator("AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "CDP")
    @classmethod
    def must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Sensor values must be finite numbers.")
        return value


class BatchPredictionRequest(BaseModel):
    readings: list[SensorInput] = Field(min_length=1, max_length=500)


class ExplainRequest(SensorInput):
    target: Literal["TEY", "CO", "NOX"] = "TEY"


class DriftRequest(BaseModel):
    readings: list[SensorInput] = Field(min_length=30, max_length=10000)


class AssistantRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
