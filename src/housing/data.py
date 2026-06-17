"""Data acquisition, validation and cleansing.

Data stages:
  * load California housing from sklearn and scale the target to dollars
  * schema validation
  * missing-value / duplicate checks
  * IQR-based outlier removal
"""
from __future__ import annotations

import logging

import pandas as pd
from sklearn.datasets import fetch_california_housing

from .config import load_config

logger = logging.getLogger(__name__)


def load_raw_data() -> pd.DataFrame:
    """Fetch the California housing dataset as a DataFrame.

    The sklearn target is in units of $100k; we scale it to actual dollars to
    match the notebook (``median_house_value``).
    """
    cfg = load_config()["data"]
    bunch = fetch_california_housing()
    df = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    df[cfg["target_column"]] = bunch.target * cfg["target_scale"]
    logger.info("Loaded raw data with shape %s", df.shape)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Assert the expected columns are present and in the expected order."""
    expected = load_config()["data"]["expected_columns"]
    actual = list(df.columns)
    if actual != expected:
        raise ValueError(
            f"Schema validation failed.\n  expected: {expected}\n  actual:   {actual}"
        )
    logger.info("Schema validation passed (%d columns)", len(expected))


def check_quality(df: pd.DataFrame) -> dict:
    """Return a small data-quality report (missing values, duplicates)."""
    report = {
        "n_rows": int(len(df)),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    logger.info("Data quality: %s", report)
    return report


def remove_outliers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Remove rows that are outliers in any of ``columns`` using the IQR method.

    A row is dropped if any listed column falls outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    """
    q1 = df[columns].quantile(0.25)
    q3 = df[columns].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = ((df[columns] < lower) | (df[columns] > upper)).any(axis=1)
    cleaned = df[~mask].copy()
    logger.info("Outlier removal: %d -> %d rows", len(df), len(cleaned))
    return cleaned


def get_clean_data() -> pd.DataFrame:
    """Full data stage: load -> validate -> clean outliers."""
    cfg = load_config()["data"]
    df = load_raw_data()
    validate_schema(df)
    check_quality(df)
    return remove_outliers(df, cfg["outlier_columns"])
