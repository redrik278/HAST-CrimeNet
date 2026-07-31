.PHONY: install test lint demo prepare train baselines figures clean

install:
	pip install -e .

test:
	pytest

lint:
	ruff check src tests scripts

demo:
	hast-crimenet demo --config configs/hast_crimenet.yaml

prepare:
	hast-crimenet prepare --config configs/hast_crimenet.yaml --schema configs/data_schema.yaml

train:
	hast-crimenet train --config configs/hast_crimenet.yaml

baselines:
	python scripts/run_baselines.py --config configs/hast_crimenet.yaml

figures:
	python scripts/generate_figures.py --results outputs --out paper/figures

clean:
	rm -rf outputs/* .pytest_cache .ruff_cache build dist *.egg-info
