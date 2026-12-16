.PHONY: install dev test lint serve experiment docker-build docker-run

install:
	uv sync

dev:
	uv sync --all-extras

test:
	uv run pytest

lint:
	uv run ruff check app/ tests/

serve:
	uv run uvicorn app.main:app --reload

experiment:
	uv run python -m app.run_experiment experiments/nist-chunking-comparison.json

docker-build:
	docker build -t doc-summarizer .

docker-run:
	docker run --rm -p 8000:8000 -v "$$(pwd)/data:/app/data" -v "$$(pwd)/evals:/app/evals" --env-file .env doc-summarizer
