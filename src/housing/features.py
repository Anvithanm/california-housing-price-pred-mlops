"""Feature engineering and selection.

Create two engineered features, then keep the final
feature set chosen via SelectKBest + correlation analysis.
"""
from __future__ import annotations

import logging

import pandas as pd

from .config import load_config

logger = logging.getLogger(__name__)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features used in the notebook.

    * ``RoomsPerHousehold`` = AveRooms * Population / HouseAge
    * ``BedroomsPerRoom``   = AveBedrms / AveRooms
    """
    df = df.copy()
    df["RoomsPerHousehold"] = df["AveRooms"] * df["Population"] / df["HouseAge"]
    df["BedroomsPerRoom"] = df["AveBedrms"] / df["AveRooms"]
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the final feature matrix X (selected columns) and target y."""
    cfg = load_config()
    target = cfg["data"]["target_column"]
    selected = cfg["features"]["selected"]

    df = engineer_features(df)
    X = df[selected]
    y = df[target]
    logger.info("Feature matrix: %s, features=%s", X.shape, selected)
    return X, y
