"""Model construction.

Builds the sklearn Pipeline (StandardScaler + regressor) used in the notebook.
The regressor is chosen from config so the same code trains XGBoost or the
Linear Regression baseline.
"""
from __future__ import annotations

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import load_config


def build_pipeline(model_name: str | None = None) -> Pipeline:
    """Return a scaler + regressor pipeline for the configured model."""
    cfg = load_config()["model"]
    model_name = model_name or cfg["name"]

    if model_name == "xgboost":
        regressor = XGBRegressor(**cfg["xgboost"])
    elif model_name == "linear":
        regressor = LinearRegression()
    else:
        raise ValueError(f"Unknown model '{model_name}'. Use 'xgboost' or 'linear'.")

    return Pipeline([("scaler", StandardScaler()), ("regressor", regressor)])
