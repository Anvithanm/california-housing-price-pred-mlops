"""OPTIONAL: train & deploy the XGBoost model on AWS SageMaker.

This mirrors the notebook's SageMaker experiment that was performed. It is intentionally separate from
the local pipeline and only runs when you have AWS credentials configured and
``aws.enabled: true`` in config.yaml.

Usage:
    python scripts/deploy_sagemaker.py            # training job only
    python scripts/deploy_sagemaker.py --batch    # also run a Batch Transform job
    python scripts/deploy_sagemaker.py --deploy   # also create a real-time endpoint

Requires: pip install "california-housing-mlops[aws]"  (sagemaker, boto3)
"""
from __future__ import annotations

import argparse
import logging
import os

import pandas as pd
from sklearn.model_selection import train_test_split

# Allow running as a standalone script: add src/ to path.
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from housing.config import load_config  # noqa: E402
from housing.data import get_clean_data  # noqa: E402
from housing.features import split_xy  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(deploy: bool, batch: bool) -> None:
    cfg = load_config()
    aws = cfg["aws"]
    if not aws.get("enabled"):
        raise SystemExit("AWS deployment disabled. Set aws.enabled: true in config.yaml.")

    import sagemaker  # imported lazily so the package works without the aws extra
    from sagemaker.inputs import TrainingInput

    session = sagemaker.Session()
    bucket = aws["bucket"] or session.default_bucket()
    prefix = aws["key_prefix"]
    role = sagemaker.get_execution_role()

    # Build the same train/test split as the local pipeline.
    X, y = split_xy(get_clean_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=cfg["data"]["random_state"]
    )

    # SageMaker XGBoost expects target as the FIRST column, no header.
    train_df = pd.concat([y_train.reset_index(drop=True), X_train.reset_index(drop=True)], axis=1)
    os.makedirs("data", exist_ok=True)
    train_csv = "data/sm_train.csv"
    train_df.to_csv(train_csv, index=False, header=False)
    train_s3 = session.upload_data(train_csv, bucket=bucket, key_prefix=f"{prefix}/train")
    logger.info("Uploaded training data -> %s", train_s3)

    container = sagemaker.image_uris.retrieve("xgboost", session.boto_region_name, "1.2-1")
    estimator = sagemaker.estimator.Estimator(
        container,
        role,
        instance_count=1,
        instance_type=aws["instance_type"],
        output_path=f"s3://{bucket}/{prefix}/output",
        sagemaker_session=session,
    )
    xgb_cfg = cfg["model"]["xgboost"]
    estimator.set_hyperparameters(
        objective=xgb_cfg["objective"],
        num_round=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        eta=xgb_cfg["learning_rate"],
    )
    estimator.fit({"train": TrainingInput(train_s3, content_type="text/csv")})
    logger.info("SageMaker training job complete.")

    if batch:
        # Batch Transform: score the held-out test set as a file, write results
        # to S3, and let SageMaker tear the instance down automatically.
        # Input must be features only — no target column, no header.
        test_csv = "data/sm_test.csv"
        X_test.reset_index(drop=True).to_csv(test_csv, index=False, header=False)
        test_s3 = session.upload_data(test_csv, bucket=bucket, key_prefix=f"{prefix}/test")
        logger.info("Uploaded batch input -> %s", test_s3)

        batch_output = f"s3://{bucket}/{prefix}/batch-output"
        transformer = estimator.transformer(
            instance_count=1,
            instance_type=aws["instance_type"],
            output_path=batch_output,
        )
        transformer.transform(test_s3, content_type="text/csv", split_type="Line")
        transformer.wait()
        logger.info("Batch transform complete. Predictions written to %s", batch_output)

    if deploy:
        predictor = estimator.deploy(initial_instance_count=1, instance_type=aws["instance_type"])
        logger.info("Endpoint deployed: %s", predictor.endpoint_name)
        logger.info("Remember to delete the endpoint to avoid charges: predictor.delete_endpoint()")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true", help="Also create a real-time endpoint.")
    parser.add_argument("--batch", action="store_true",
                        help="Run a Batch Transform job over the held-out test set.")
    args = parser.parse_args()
    main(args.deploy, args.batch)
