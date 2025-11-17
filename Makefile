.PHONY: preprocess train evaluate lint test

preprocess:
	python -m src.data.clean --input data/raw/raw_data.csv --output data/processed/processed_data.parquet

train:
	python -m src.models.learners --train --config experiments/exp_learners_compare.yaml

evaluate:
	python -m src.evaluation.uplift_metrics --evaluate --preds artifacts/predictions.csv

test:
	pytest -q
