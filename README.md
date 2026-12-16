# Doc Summarizer

LLM-powered document summarization PoC that ingests PDFs, chunks them with configurable strategies, generates hierarchical map/reduce summaries via Azure OpenAI, and evaluates quality against reference points.

The central engineering question: **Which chunking strategy gives the best summary quality for the cost and latency?**

## Architecture

```
PDF --> Parse (PyMuPDF) --> Chunk (fixed | structure-aware) --> Summarize (map/reduce) --> Evaluate
```

- **Parsing**: Extracts text blocks with font metadata, detects headings, strips repeated headers/footers
- **Chunking**: Two strategies with configurable size/overlap
  - `fixed` -- character-based splits with boundary cascade (paragraph, line, sentence, hard cut)
  - `structure_aware` -- groups text blocks by detected section headings, splits within sections as needed
- **Summarization**: Hierarchical map/reduce -- chunk summaries, section summaries, document summary
- **Evaluation**: Coverage checking against golden reference points with a three-tier fallback:
  1. **LLM-as-judge + embeddings** -- embedding similarity scores plus a separate LLM judge for yes/no verdicts (requires judge deployment)
  2. **Embedding semantic matching** -- cosine similarity against summary sentences (threshold 0.60, requires embeddings deployment)
  3. **Keyword matching** -- keyword extraction with 50% match threshold (no external dependencies)

All chunks, intermediate summaries, and final outputs are stored as JSON on disk for traceability.

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for dependency management
- Azure OpenAI API access

### Setup

```bash
# Install dependencies
make dev

# Configure environment
cp .env.example .env
# Edit .env with your Azure OpenAI credentials
```

### Environment Variables

| Variable | Description |
|---|---|
| `AZURE_OPENAI_API_KEY` | Your Azure OpenAI API key |
| `AZURE_OPENAI_ENDPOINT` | Resource endpoint (e.g., `https://your-resource.openai.azure.com`) |
| `AZURE_OPENAI_DEPLOYMENT` | Deployment name for summarization (e.g., `gpt-56-luna`) |
| `AZURE_OPENAI_API_VERSION` | API version (e.g., `2024-12-01-preview`) |
| `AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT` | Deployment name for embeddings (enables semantic evaluation) |
| `AZURE_OPENAI_JUDGE_DEPLOYMENT` | Deployment name for LLM-as-judge (enables judge evaluation, should differ from summarization model) |

### Run the API

```bash
make serve
# API available at http://localhost:8000
```

## API Endpoints

### `GET /health`
Health check.

### `POST /ingest`
Ingest a PDF document.
```json
{
  "file_path": "path/to/document.pdf",
  "document_id": "my-doc",
  "source": "optional source label"
}
```

### `POST /summarize`
Parse, chunk, and summarize a document.
```json
{
  "file_path": "path/to/document.pdf",
  "chunk_strategy": "structure_aware",
  "chunk_size": 1200,
  "overlap": 150,
  "summary_type": "executive"
}
```
Returns the summary text along with token counts, latency, and LLM call count.

### `POST /evaluate`
Run summarization and evaluate against reference-point eval cases.
```json
{
  "document_id": "nist-ai-100-1",
  "chunk_strategy": "structure_aware",
  "chunk_size": 1200,
  "overlap": 150
}
```

### `GET /cases`
List evaluation cases. Optional `?document_id=` filter.

### `GET /results`
List all evaluation run results as JSON.

### `GET /results/comparison`
Download a comparison CSV of all evaluation runs.

## Running Experiments

The experiment runner iterates over multiple chunking configurations, runs the full pipeline for each, and generates a comparison CSV.

### Default experiment (NIST AI RMF)

```bash
# Place the NIST AI RMF PDF at data/documents/nist-ai-100-1.pdf
make experiment
```

This runs 6 configurations (fixed x 3 sizes + structure_aware x 3 sizes) and writes results to `evals/results/`.

### Custom experiments

Create a JSON config file:
```json
{
  "name": "my-experiment",
  "document_id": "my-doc",
  "file_path": "data/documents/my-doc.pdf",
  "configs": [
    {"strategy": "fixed", "chunk_size": 800, "overlap": 100},
    {"strategy": "structure_aware", "chunk_size": 1200, "overlap": 150}
  ]
}
```

Run it:
```bash
uv run python -m app.run_experiment path/to/config.json
```

### Writing eval cases

Add JSON files to `evals/cases/`:
```json
{
  "case_id": "my-doc-executive",
  "document_id": "my-doc",
  "task": "executive",
  "reference_points": [
    "Key fact the summary should mention",
    "Another important concept to cover"
  ]
}
```

Each reference point is checked against the summary. When embeddings and/or a judge deployment are configured, evaluation uses semantic similarity and LLM verdicts; otherwise it falls back to keyword matching.

## Configuration

Default settings in `config/default.yaml`:

```yaml
chunking:
  strategy: structure_aware
  chunk_size: 1200
  overlap: 150

summarization:
  summary_type: executive
  temperature: 0.3
  max_tokens: 2048
```

## Docker

```bash
make docker-build
make docker-run
```

The Docker run command mounts `data/` and `evals/` volumes for persistence.

## Development

```bash
make dev        # Install with dev dependencies
make test       # Run tests (75 tests)
make lint       # Run ruff linter
make serve      # Start dev server with hot reload
```

## Project Structure

```
app/
  api/routes.py                 # FastAPI endpoints
  config.py                     # Settings (YAML + env vars)
  main.py                       # App entrypoint
  models/document.py            # Document/page/block models
  run_experiment.py             # CLI experiment runner
  services/
    chunking/                   # Fixed + structure-aware chunkers
    evaluation/                 # Reference-point coverage evaluation
    experiment/                 # Multi-config experiment runner
    ingestion/                  # PDF ingestion service
    parsing/                    # PyMuPDF parser
    summarization/              # Map/reduce pipeline, Azure OpenAI client
config/default.yaml             # Default chunking/summarization settings
evals/cases/                    # Golden reference-point eval cases
experiments/                    # Experiment configuration files
tests/                          # 75 tests across 9 test files
```
