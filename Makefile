.PHONY: install train serve test lint docker clean

install:
	pip install -e ".[tracking,viz,dev]"

train:
	python -m housing.train

train-linear:
	python -m housing.train --model linear

serve:
	uvicorn api.main:app --reload

batch-predict:
	python scripts/batch_predict.py --input data/sample_houses.csv --output data/predictions.csv

test:
	pytest -m "not slow"

test-all:
	pytest

lint:
	ruff check src api tests

docker:
	docker build -t housing-api .

clean:
	rm -rf models/*.joblib models/*.json data/*.csv mlruns __pycache__
