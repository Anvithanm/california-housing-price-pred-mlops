import pandas as pd
import pytest

from housing.data import check_quality, remove_outliers, validate_schema


def test_remove_outliers_drops_extreme_rows():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 1000], "b": [1, 1, 1, 1, 1]})
    cleaned = remove_outliers(df, ["a"])
    assert 1000 not in cleaned["a"].values
    assert len(cleaned) == 4


def test_validate_schema_rejects_wrong_columns():
    df = pd.DataFrame({"wrong": [1], "columns": [2]})
    with pytest.raises(ValueError):
        validate_schema(df)


def test_check_quality_counts_duplicates():
    df = pd.DataFrame({"a": [1, 1], "b": [2, 2]})
    report = check_quality(df)
    assert report["duplicate_rows"] == 1
    assert report["missing_total"] == 0
