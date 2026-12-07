"""FlightSense prediction callable for the agent demo.

Place this file beside delay_model.joblib, model_feature_schema.json, and
history_rate_lookup.json in 05_results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

_HERE = Path(__file__).resolve().parent
_MODEL_PATH = _HERE / "delay_model.joblib"
_SCHEMA_PATH = _HERE / "model_feature_schema.json"
_HISTORY_PATH = _HERE / "history_rate_lookup.json"
_MODEL = None
_FEATURES = None
_MODEL_LABEL = None
_HISTORY_LOOKUP = None
_HISTORY_FIELDS = (
    "HIST_ROUTE_DELAY_RATE",
    "HIST_AIRLINE_DELAY_RATE",
    "HIST_ORIGIN_HOUR_DELAY_RATE",
)


def _load_artifacts():
    global _MODEL, _FEATURES, _MODEL_LABEL, _HISTORY_LOOKUP
    if _MODEL is None:
        if not _MODEL_PATH.exists() or not _SCHEMA_PATH.exists():
            raise FileNotFoundError(
                "FlightSense model artifacts are missing. Run 02_models.ipynb first "
                "so delay_model.joblib and model_feature_schema.json are saved beside model_tools.py."
            )
        _MODEL = joblib.load(_MODEL_PATH)
        with _SCHEMA_PATH.open(encoding="utf-8") as f:
            schema = json.load(f)
        _FEATURES = schema["features"]
        _MODEL_LABEL = "_".join(
            str(schema.get(key, value))
            for key, value in (
                ("model", "model"),
                ("feature_set", "features"),
                ("weighting", "unweighted"),
            )
        )
        if any(name in _FEATURES for name in _HISTORY_FIELDS):
            if not _HISTORY_PATH.exists():
                raise FileNotFoundError(
                    "history_rate_lookup.json is required to align Oct-Dec agent inputs "
                    "with the model's trained history-rate convention."
                )
            with _HISTORY_PATH.open(encoding="utf-8") as f:
                _HISTORY_LOOKUP = json.load(f)
    return _MODEL, _FEATURES, _MODEL_LABEL


def _aligned_features(features: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    values = {name: features[name] for name in columns}
    if _HISTORY_LOOKUP is None:
        return values
    try:
        month = int(float(features.get("MONTH")))
    except (TypeError, ValueError):
        month = None
    if month not in _HISTORY_LOOKUP.get("apply_to_months", []):
        return values

    fallback = float(_HISTORY_LOOKUP["global_fallback_rate"])
    route_key = f"{features.get('ORIGIN')}|{features.get('DEST')}"
    carrier_key = str(features.get("OP_UNIQUE_CARRIER"))
    try:
        hour_key = f"{features.get('ORIGIN')}|{int(float(features.get('DEP_HOUR')))}"
    except (TypeError, ValueError):
        hour_key = ""
    values["HIST_ROUTE_DELAY_RATE"] = _HISTORY_LOOKUP["route_rates"].get(route_key, fallback)
    values["HIST_AIRLINE_DELAY_RATE"] = _HISTORY_LOOKUP["carrier_rates"].get(carrier_key, fallback)
    values["HIST_ORIGIN_HOUR_DELAY_RATE"] = _HISTORY_LOOKUP["origin_hour_rates"].get(hour_key, fallback)
    return values


def predict_delay(features: dict[str, Any]) -> dict[str, Any]:
    """Return one flight's delay probability using the saved safe model schema.

    For Oct-Dec 2024, replace static parquet history rates with the same
    latest-prior-day rates used during model training and holdout scoring.
    """
    if not isinstance(features, dict):
        raise TypeError("features must be a dictionary for one flight")
    model, columns, model_label = _load_artifacts()
    missing = [name for name in columns if name not in features]
    if missing:
        raise ValueError(f"Missing required safe model features: {missing}")

    values = _aligned_features(features, columns)
    row = pd.DataFrame([values], columns=columns)
    probability = float(model.predict_proba(row)[0, 1])
    return {
        "prob_delay": probability,
        "model": model_label,
        "history_rate_mode": "trained_prior_day_rates" if _HISTORY_LOOKUP is not None else "schema_inputs",
    }
