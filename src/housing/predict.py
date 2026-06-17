"""Inference helper: load the trained artifact and predict on new records."""
from __future__ import annotations

import functools

import joblib
import pandas as pd

from .config import abs_path, load_config


@functools.lru_cache(maxsize=1)
def load_model() -> dict:
    """Load and cache the persisted {pipeline, features} artifact."""
    path = abs_path(load_config()["paths"]["model_file"])
    return joblib.load(path)


def predict(records: list[dict]) -> list[float]:
    """Predict median house value(s) for a list of feature dicts."""
    artifact = load_model()
    features = artifact["features"]
    X = pd.DataFrame(records)[features]  # enforce column order
    preds = artifact["pipeline"].predict(X)
    return [float(p) for p in preds]
