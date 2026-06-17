import pandas as pd

from housing.config import load_config
from housing.features import engineer_features, split_xy


def _sample_df():
    return pd.DataFrame({
        "MedInc": [3.0, 4.0],
        "HouseAge": [10.0, 20.0],
        "AveRooms": [5.0, 6.0],
        "AveBedrms": [1.0, 1.2],
        "Population": [100.0, 200.0],
        "AveOccup": [3.0, 2.5],
        "Latitude": [34.0, 35.0],
        "Longitude": [-118.0, -119.0],
        "median_house_value": [200000.0, 300000.0],
    })


def test_engineer_features_adds_expected_columns():
    out = engineer_features(_sample_df())
    assert "RoomsPerHousehold" in out.columns
    assert "BedroomsPerRoom" in out.columns
    # BedroomsPerRoom = AveBedrms / AveRooms
    assert out["BedroomsPerRoom"].iloc[0] == 1.0 / 5.0


def test_split_xy_uses_selected_features():
    X, y = split_xy(_sample_df())
    assert list(X.columns) == load_config()["features"]["selected"]
    assert len(y) == 2
