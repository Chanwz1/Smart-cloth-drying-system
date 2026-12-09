"""Load the exported pipeline and use its validation-selected threshold."""

import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import FEATURES, MODEL_FILENAME, MODEL_FILES, NOTEBOOK_OUTPUT, ROOT


class ModelError(RuntimeError):
    """The trained model is unavailable or cannot make a valid prediction."""


@dataclass(frozen=True)
class RainPrediction:
    probability: float
    threshold: float
    high_risk: bool
    model_name: str
    rain_threshold_mm: float


def _model_path() -> Path:
    override = os.environ.get("DRYING_MODEL_PATH")
    paths = (
        (ROOT / Path(override).expanduser(),) if override else (
            NOTEBOOK_OUTPUT / MODEL_FILENAME,
            ROOT / "Assignment_Final_rerun_outputs" / MODEL_FILENAME,
            ROOT / MODEL_FILENAME,
        )
    )
    for path in paths:
        if path.is_file():
            return path
    raise ModelError("Trained model file missing. Run the notebook through its model export cell (see README.md).")


def _load_at(path: Path) -> dict:
    try:
        stat = path.stat()
        return _read_model(path, stat.st_mtime_ns, stat.st_size)
    except OSError as exc:
        raise ModelError("The exported model file could not be accessed.") from exc


def load_model(model_name: str | None = None) -> dict:
    path = _model_path()
    reference = _load_at(path)
    if model_name is None or model_name == reference["model_name"]:
        return reference
    return _load_comparison_model(model_name, path.parent / "comparison_models", reference)


def _load_comparison_model(name: str, directory: Path, reference: dict) -> dict:
    filename = MODEL_FILES.get(name)
    if filename is None:
        raise ModelError("Unknown prediction model.")
    path = directory / filename
    if not path.is_file():
        raise ModelError(f"Export missing for {name}. See the comparison export steps in README.md.")
    package = _load_at(path)
    if package["model_name"] != name or any(
        package.get(key) != reference.get(key)
        for key in ("target", "rain_threshold_mm", "training_period", "validation_period", "random_state")
    ):
        raise ModelError(f"The {name} export does not match the notebook's reference export.")
    return package


def load_comparison_models(selected: dict) -> tuple[dict, dict[str, str]]:
    packages, issues = {}, {}
    path = _model_path()
    reference = _load_at(path)
    for name in MODEL_FILES:
        if name == selected["model_name"]:
            continue
        try:
            packages[name] = reference if name == reference["model_name"] else _load_comparison_model(
                name, path.parent / "comparison_models", reference,
            )
        except ModelError as exc:
            issues[name] = str(exc)
    return packages, issues


@st.cache_resource(show_spinner=False, max_entries=4)
def _read_model(path: Path, modified_ns: int, size: int) -> dict:
    # The file metadata is part of the cache key so a fresh export is reloaded.
    try:
        package = joblib.load(path)
        pipeline = package["model"]
        features = tuple(package["features"])
        threshold = float(package["threshold"])
        rain_threshold = float(package["rain_threshold_mm"])
        if (
            features != FEATURES or tuple(pipeline.feature_names_in_) != FEATURES
            or tuple(pipeline.classes_) != (0, 1) or not callable(pipeline.predict_proba)
            or not 0 <= threshold <= 1 or not np.isfinite(rain_threshold) or rain_threshold < 0
            or not isinstance(package["model_name"], str) or not package["model_name"].strip()
            or package["target"] != "target_1h"
        ):
            raise ValueError("Unexpected model package schema")
    except Exception as exc:
        raise ModelError("The model export is incompatible. Check the package versions or regenerate it from the notebook.") from exc
    return package


def predict_rain(package: dict, row: pd.DataFrame) -> RainPrediction:
    if len(row) != 1 or tuple(row.columns) != FEATURES:
        raise ModelError("The weather feature row does not match the trained model.")
    try:
        pipeline = package["model"]
        probability = float(pipeline.predict_proba(row)[0, 1])
        if not 0 <= probability <= 1:
            raise ValueError("Invalid model probability")
    except Exception as exc:
        raise ModelError("The trained model could not score the current weather.") from exc

    threshold = float(package["threshold"])
    return RainPrediction(
        probability, threshold, probability >= threshold,
        package["model_name"], float(package["rain_threshold_mm"]),
    )


def score_comparison(row: pd.DataFrame, selected: dict, risk: RainPrediction) -> tuple[dict, dict[str, str]]:
    """Score the other fitted pipelines on the identical model input."""
    predictions = {risk.model_name: risk}
    try:
        comparisons, issues = load_comparison_models(selected)
    except ModelError as exc:
        return predictions, {name: str(exc) for name in MODEL_FILES if name != risk.model_name}
    for name, model in comparisons.items():
        try:
            predictions[name] = predict_rain(model, row)
        except ModelError as exc:
            issues[name] = str(exc)
    return predictions, issues
