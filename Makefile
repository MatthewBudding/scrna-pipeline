DATASET ?= pbmc3k
PIPELINE_CONFIG ?= config/pipeline.yaml

.PHONY: install run test lint clean-data

install:
	pip install -e ".[dev]"

run:
	scrna-pipeline run --config $(PIPELINE_CONFIG) --dataset config/datasets/$(DATASET).yaml

test:
	pytest

lint:
	ruff check src tests

clean-data:
	find data -mindepth 2 -not -name .gitkeep -delete
