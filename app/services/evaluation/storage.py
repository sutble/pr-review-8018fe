import csv
import json
from pathlib import Path

from app.services.evaluation.models import EvalRunResult


def save_run(result: EvalRunResult, evals_dir: Path) -> Path:
    runs_dir = evals_dir / "results" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    existing = list(runs_dir.glob("run-*.json"))
    next_num = len(existing) + 1
    path = runs_dir / f"run-{next_num:03d}.json"

    with open(path, "w") as f:
        json.dump(result.model_dump(), f, indent=2)
    return path


def load_runs(evals_dir: Path) -> list[EvalRunResult]:
    runs_dir = evals_dir / "results" / "runs"
    if not runs_dir.exists():
        return []

    runs = []
    for path in sorted(runs_dir.glob("run-*.json")):
        with open(path) as f:
            runs.append(EvalRunResult(**json.load(f)))
    return runs


def generate_comparison_csv(evals_dir: Path) -> Path:
    runs = load_runs(evals_dir)
    csv_path = evals_dir / "results" / "comparison.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case_id",
        "eval_method",
        "strategy",
        "chunk_size",
        "overlap",
        "model",
        "prompt_version",
        "coverage",
        "covered",
        "total_refs",
        "compression",
        "input_tokens",
        "output_tokens",
        "llm_calls",
        "latency_ms",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            writer.writerow({
                "case_id": run.case_id,
                "eval_method": _infer_eval_method(run),
                "strategy": run.chunk_strategy,
                "chunk_size": run.chunk_size,
                "overlap": run.overlap,
                "model": run.model,
                "prompt_version": run.prompt_version,
                "coverage": f"{run.coverage_score:.2f}",
                "covered": run.covered_count,
                "total_refs": run.total_reference_points,
                "compression": f"{run.compression_ratio:.1f}",
                "input_tokens": run.input_tokens,
                "output_tokens": run.output_tokens,
                "llm_calls": run.llm_calls,
                "latency_ms": run.latency_ms,
            })

    return csv_path


def _infer_eval_method(run: EvalRunResult) -> str:
    for rr in run.reference_results:
        if rr.llm_verdict is not None:
            return "llm_judge"
        if rr.similarity_score > 0:
            return "embedding"
    return "keyword"
