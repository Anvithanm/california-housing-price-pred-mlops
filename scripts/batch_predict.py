"""Local batch inference.

Score a whole CSV of records at once using the trained model artifact and
write the predictions to an output CSV. This is the local, no-AWS equivalent
of SageMaker Batch Transform.

The input CSV may contain either:
  * the 5 selected features directly
    (MedInc, AveRooms, AveBedrms, AveOccup, BedroomsPerRoom), or
  * the raw California-housing columns (AveRooms, AveBedrms, ...), in which
    case the engineered features are computed automatically.

Usage:
    python scripts/batch_predict.py --input data/houses.csv --output data/predictions.csv
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import pandas as pd

# Allow running as a standalone script: add src/ to path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from housing.config import load_config  # noqa: E402
from housing.features import engineer_features  # noqa: E402
from housing.predict import load_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _build_feature_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return a DataFrame with exactly the selected feature columns.

    If the engineered feature(s) are missing but the raw columns needed to
    derive them are present, engineer them first.
    """
    missing = [f for f in features if f not in df.columns]
    if missing:
        logger.info("Engineering missing features from raw columns: %s", missing)
        df = engineer_features(df)
    still_missing = [f for f in features if f not in df.columns]
    if still_missing:
        raise ValueError(
            f"Input is missing required columns and they cannot be engineered: {still_missing}"
        )
    return df[features]


def batch_predict(input_path: str, output_path: str) -> pd.DataFrame:
    """Predict for every row in ``input_path`` and write results to ``output_path``."""
    artifact = load_model()
    features = artifact["features"]

    df = pd.read_csv(input_path)
    logger.info("Read %d rows from %s", len(df), input_path)

    X = _build_feature_matrix(df, features)
    df["predicted_median_house_value"] = artifact["pipeline"].predict(X)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Wrote %d predictions -> %s", len(df), output_path)
    return df


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Local batch inference over a CSV.")
    parser.add_argument("--input", required=True, help="Path to the input CSV.")
    parser.add_argument(
        "--output",
        default="data/predictions.csv",
        help="Where to write predictions (default: data/predictions.csv).",
    )
    args = parser.parse_args()
    try:
        batch_predict(args.input, args.output)
    except FileNotFoundError as exc:
        model_file = cfg["paths"]["model_file"]
        raise SystemExit(
            f"Could not find a required file ({exc}). "
            f"Have you trained the model? Expected artifact at {model_file} (run: make train)."
        )


if __name__ == "__main__":
    main()
