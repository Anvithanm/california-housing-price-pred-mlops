"""End-to-end smoke test: train both models and check the API contract.

Marked slow because it fetches the dataset and fits a model.
"""
import pytest

from housing.evaluate import regression_metrics
from housing.model import build_pipeline


def test_metrics_keys():
    m = regression_metrics([1, 2, 3], [1.1, 2.0, 2.9])
    assert set(m) == {"mse", "rmse", "mae", "r2"}


def test_build_pipeline_variants():
    assert build_pipeline("linear").steps[-1][0] == "regressor"
    assert build_pipeline("xgboost").steps[-1][0] == "regressor"
    with pytest.raises(ValueError):
        build_pipeline("nope")


@pytest.mark.slow
def test_train_and_predict(tmp_path, monkeypatch):
    """Train a quick linear model and predict through the package API."""
    from housing import train as train_mod

    metrics = train_mod.train("linear")
    assert metrics["r2"] > 0  # the linear baseline should explain some variance

    # predict() reloads from disk; clear the cache first.
    from housing import predict as predict_mod
    predict_mod.load_model.cache_clear()
    preds = predict_mod.predict([
        {"MedInc": 3.5, "AveRooms": 5.2, "AveBedrms": 1.0, "AveOccup": 3.0, "BedroomsPerRoom": 0.2}
    ])
    assert len(preds) == 1 and isinstance(preds[0], float)
