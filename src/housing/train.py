"""Training pipeline with cross-validation and MLflow tracking.

Run as a module:  python -m housing.train  [--model xgboost|linear]
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import joblib
from sklearn.model_selection import cross_val_score, train_test_split

from .config import abs_path, load_config
from .data import get_clean_data
from .evaluate import regression_metrics
from .features import split_xy
from .model import build_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _try_mlflow():
    """Return the mlflow module if available, else None (tracking is optional)."""
    try:
        import mlflow  # noqa: WPS433 (optional dependency)

        return mlflow
    except ImportError:
        logger.warning("mlflow not installed; skipping experiment tracking.")
        return None


def train(model_name: str | None = None) -> dict:
    """Train the configured model end-to-end and persist the artifact + metrics."""
    cfg = load_config()
    data_cfg = cfg["data"]
    model_name = model_name or cfg["model"]["name"]

    # Data + features
    df = get_clean_data()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=data_cfg["test_size"], random_state=data_cfg["random_state"]
    )

    pipeline = build_pipeline(model_name)

    # Cross-validation on the training set (neg MSE, like the notebook)
    cv_folds = cfg["training"]["cv_folds"]
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv_folds, scoring="neg_mean_squared_error"
    )
    cv_mse_mean = float(-cv_scores.mean())
    cv_mse_std = float(cv_scores.std())
    logger.info("%s CV MSE: %.2f ± %.2f", model_name, cv_mse_mean, cv_mse_std)

    # Fit on full training data, evaluate on held-out test set
    pipeline.fit(X_train, y_train)
    metrics = regression_metrics(y_test, pipeline.predict(X_test))
    metrics["cv_mse_mean"] = cv_mse_mean
    metrics["cv_mse_std"] = cv_mse_std
    logger.info("Test metrics: %s", metrics)

    # Persist artifact + metrics
    model_path = abs_path(cfg["paths"]["model_file"])
    metrics_path = abs_path(cfg["paths"]["metrics_file"])
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": list(X.columns)}, model_path)
    with open(metrics_path, "w") as fh:
        json.dump({"model": model_name, **metrics}, fh, indent=2)
    logger.info("Saved model -> %s", model_path)

    _log_to_mlflow(cfg, model_name, metrics, model_path)
    return metrics


def _log_to_mlflow(cfg: dict, model_name: str, metrics: dict, model_path: str) -> None:
    mlflow = _try_mlflow()
    if mlflow is None:
        return
    tracking_uri = cfg["mlflow"].get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=model_name):
        params = cfg["model"].get(model_name, {}) if isinstance(cfg["model"].get(model_name), dict) else {}
        mlflow.log_params(params)
        mlflow.log_param("model_name", model_name)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the housing price model.")
    parser.add_argument("--model", choices=["xgboost", "linear"], default=None,
                        help="Override the model in config.yaml.")
    args = parser.parse_args()
    train(args.model)


if __name__ == "__main__":
    main()
