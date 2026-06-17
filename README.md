# California Housing — MLOps Project

End-to-end machine learning project that predicts the median house value for
California districts using an **XGBoost regressor**. Refactored from a Jupyter
notebook ([notebooks/Assignment_5_ML_Pipeline.ipynb](notebooks/Assignment_5_ML_Pipeline.ipynb))
into a modular, tested, and deployable MLOps pipeline.

## What it does

```
fetch data ─▶ validate schema ─▶ clean (IQR outliers) ─▶ engineer features
          ─▶ select features ─▶ train (CV) ─▶ evaluate ─▶ persist + track (MLflow)
          ─▶ serve (FastAPI / Docker)        └─▶ optional: deploy to AWS SageMaker
```

The model uses 5 features (`MedInc`, `AveRooms`, `AveBedrms`, `AveOccup`,
`BedroomsPerRoom`) chosen via `SelectKBest` + correlation analysis, with IQR
outlier removal and a `StandardScaler + XGBoost` pipeline.

## Architecture

The notebook's three-layer design (Data → ML → SageMaker deployment) has been
re-architected around a config-driven, locally-runnable pipeline with serving,
tracking, CI/CD, and **optional** AWS deployment.

![ML pipeline architecture](docs/architecture.png)

> Diagram source: [docs/architecture.dot](docs/architecture.dot) — regenerate with
> `dot -Tpng docs/architecture.dot -o docs/architecture.png`.

```mermaid
flowchart TB
    cfg["config/config.yaml<br/>features · hyperparams · paths"]:::cfg

    subgraph Data["Data Layer (data.py)"]
        acq["Data Acquisition<br/>fetch_california_housing"] --> val["Schema Validation<br/>& Quality Checks"] --> cln["Cleansing<br/>IQR Outlier Removal"]
    end

    subgraph Feat["Feature Layer (features.py)"]
        eng["Feature Engineering<br/>RoomsPerHousehold · BedroomsPerRoom"] --> sel["Feature Selection<br/>5 selected features"]
    end

    subgraph Train["Training Layer (train.py / model.py)"]
        pipe["Pipeline<br/>StandardScaler + XGBoost"] --> cv["Cross-Validation 5-fold"] --> ev["Evaluation<br/>MSE · RMSE · MAE · R²"]
    end

    subgraph Art["Artifacts & Tracking"]
        art["model.joblib + metrics.json"]
        mlf[("MLflow runs")]
    end

    subgraph Serve["Serving Layer"]
        prd["predict.py"] --> api["FastAPI<br/>/health · /predict"] --> dkr["Docker container"]
    end

    subgraph AWS["Optional: AWS (scripts/deploy_sagemaker.py)"]
        smt["SageMaker Training Job"] --> smb["Batch / Endpoint"]
        smt --> s3[("S3")]
    end

    subgraph CI["CI/CD"]
        gh["GitHub Actions"] --> tst["pytest + ruff"]
    end

    cfg -. drives .-> acq
    cfg -. drives .-> pipe
    cln --> eng
    sel --> pipe
    ev --> art
    ev --> mlf
    art --> prd
    sel -. optional .-> smt
    tst -. smoke-trains .-> pipe

    classDef cfg fill:#efedf5,stroke:#6a51a3;
```

## Project layout

```
├── config/config.yaml        # all paths, hyperparameters, feature list
├── src/housing/
│   ├── config.py             # config loader
│   ├── data.py               # load / validate / clean
│   ├── features.py           # feature engineering + selection
│   ├── model.py              # scaler + regressor pipeline
│   ├── train.py              # CV, fit, persist, MLflow logging
│   ├── evaluate.py           # regression metrics
│   └── predict.py            # load artifact + predict
├── api/main.py               # FastAPI prediction service
├── scripts/deploy_sagemaker.py  # OPTIONAL AWS deployment
├── tests/                    # pytest unit + e2e tests
├── Dockerfile, Makefile, .github/workflows/ci.yml
└── notebooks/                # original assignment notebook
```

## Quickstart

```bash
# 1. Install (editable, with dev + tracking + viz extras)
pip install -e ".[tracking,viz,dev]"      # or: make install

# 2. Train the model (writes models/model.joblib + models/metrics.json)
python -m housing.train                    # or: make train
python -m housing.train --model linear     # train the baseline instead

# 3. Serve predictions
uvicorn api.main:app --reload              # or: make serve
#   docs at http://localhost:8000/docs

# 4. Predict via HTTP
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":3.5,"AveRooms":5.2,"AveBedrms":1.0,"AveOccup":3.0,"BedroomsPerRoom":0.2}'
```

## Batch inference

Score a whole CSV of records at once (the local, no-AWS equivalent of SageMaker
Batch Transform). The input may have the raw housing columns — engineered
features are computed automatically.

```bash
python scripts/batch_predict.py --input data/houses.csv --output data/predictions.csv
# or, against the bundled sample:  make batch-predict
```

On AWS, the SageMaker Batch Transform path scores the held-out test set as a
file and writes predictions to S3:

```bash
python scripts/deploy_sagemaker.py --batch
```

## Testing

```bash
make test        # fast unit tests
make test-all    # includes the slow train+predict end-to-end test
```

## Experiment tracking (MLflow)

Training logs params, metrics, and the model artifact to MLflow automatically
when `mlflow` is installed. View runs locally:

```bash
mlflow ui        # then open http://localhost:5000
```

## Docker

```bash
make train                 # produce a model artifact first
make docker                # build the image
docker run -p 8000:8000 -v $(pwd)/models:/app/models housing-api
```

## Optional: AWS SageMaker

The notebook's SageMaker stage is preserved in
[scripts/deploy_sagemaker.py](scripts/deploy_sagemaker.py). It is **off by
default**. To use it:

```bash
pip install -e ".[aws]"
# set aws.enabled: true in config/config.yaml, configure AWS credentials
python scripts/deploy_sagemaker.py --deploy
```

## Configuration

Everything tunable lives in [config/config.yaml](config/config.yaml) — model
hyperparameters, the feature list, CV folds, file paths, and AWS settings.
Point `CONFIG_PATH` at an alternate file to override.
