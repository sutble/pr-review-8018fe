import json
from pathlib import Path

from app.services.summarization.models import SummarizationResult


def save_intermediate(result: SummarizationResult, data_dir: Path) -> None:
    inter_dir = data_dir / "intermediate" / result.document_id
    if inter_dir.exists():
        for old in inter_dir.glob("*.json"):
            old.unlink()
    inter_dir.mkdir(parents=True, exist_ok=True)

    for cs in result.chunk_summaries:
        path = inter_dir / f"chunk_summary_{cs.chunk_id}.json"
        with open(path, "w") as f:
            json.dump(cs.model_dump(), f, indent=2)

    for ss in result.section_summaries:
        safe_name = ss.section.replace(" ", "_").replace("/", "_")[:50] or "general"
        path = inter_dir / f"section_summary_{safe_name}.json"
        with open(path, "w") as f:
            json.dump(ss.model_dump(), f, indent=2)


def save_final(result: SummarizationResult, data_dir: Path) -> Path:
    out_dir = data_dir / "outputs" / "summaries"
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / f"{result.document_id}.json"
    output = result.model_dump()
    del output["chunk_summaries"]
    del output["section_summaries"]

    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    return path
