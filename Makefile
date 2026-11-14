.PHONY: help install lint format format-check typecheck test eval-mock eval-live run smoke docker-build clean

help:
	@echo "Secure Multi-Tenant RAG Assistant - Available Targets:"
	@echo "  make install       Install dependencies in editable mode with dev tools"
	@echo "  make lint          Run Ruff linter across codebase"
	@echo "  make format        Auto-format codebase using Ruff"
	@echo "  make format-check  Verify code formatting with Ruff"
	@echo "  make typecheck     Run Mypy static type checking on app and eval"
	@echo "  make test          Run full test suite with coverage report"
	@echo "  make eval-mock     Run evaluation benchmark harness in hermetic mock mode"
	@echo "  make eval-live     Run evaluation benchmark harness with live Ollama daemon"
	@echo "  make run           Start local Uvicorn development server"
	@echo "  make smoke         Execute end-to-end Section 14 smoke test"
	@echo "  make docker-build  Build production Docker image"
	@echo "  make clean         Remove build, cache, and test artifacts"

install:
	pip install --upgrade pip
	pip install -e ".[dev]"

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

typecheck:
	mypy app eval

test:
	pytest -v --cov=app --cov-report=term-missing

eval-mock:
	python eval/run_eval.py --mode mock

eval-live:
	python eval/run_eval.py --mode live

run:
	python -m uvicorn secure_rag:app --host 127.0.0.1 --port 8000 --no-access-log

smoke:
	python scripts/smoke_test.py

docker-build:
	docker build -t secure-rag:latest .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov *.egg-info build dist
