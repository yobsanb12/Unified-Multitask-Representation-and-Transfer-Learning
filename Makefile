.PHONY: install dev lint test check

install:
	python -m pip install -e .

dev:
	python -m pip install -e ".[dev]"

lint:
	ruff check src scripts tests

test:
	pytest

check: lint test
