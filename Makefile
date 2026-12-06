PYTHON ?= .venv/bin/python
IMAGE_NAME ?= portfolio-ms:latest
CONFIG ?= config.yaml
OUT_DIR ?= out

.PHONY: install lint typecheck test test-unit test-invariants test-stress bench run run-local verify clean

install:
	uv venv --python 3.11 .venv
	uv pip install --python .venv -r requirements.lock -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src tests

typecheck:
	$(PYTHON) -m mypy --strict src tests

test:
	$(PYTHON) -m pytest

test-unit:
	$(PYTHON) -m pytest tests/unit

test-invariants:
	$(PYTHON) -m pytest tests/invariants

test-stress:
	$(PYTHON) -m pytest tests/stress -q -n auto

bench:
	$(PYTHON) -m portfolio_ms bench --config $(CONFIG) --seeds 20 --scale 10 --out benchmarks

run:
	docker build -t $(IMAGE_NAME) .
	mkdir -p $(OUT_DIR)
	docker run --rm -v "$(PWD)/$(OUT_DIR):/app/out" $(IMAGE_NAME)

run-local:
	$(PYTHON) -m portfolio_ms run --config $(CONFIG) --out $(OUT_DIR)

verify: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage out dist build
	find . -type d -name "__pycache__" -exec rm -rf {} +
