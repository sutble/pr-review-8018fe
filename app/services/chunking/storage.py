import json
from pathlib import Path

from app.services.chunking.models import Chunk, ChunkingResult


def save_chunks(result: ChunkingResult, data_dir: Path) -> Path:
    chunk_dir = data_dir / "chunks" / result.document_id
    if chunk_dir.exists():
        for old in chunk_dir.glob("chunk_*.json"):
            old.unlink()
    chunk_dir.mkdir(parents=True, exist_ok=True)

    for chunk in result.chunks:
        path = chunk_dir / f"chunk_{chunk.chunk_index + 1:04d}.json"
        with open(path, "w") as f:
            json.dump(chunk.model_dump(), f, indent=2)

    return chunk_dir


def load_chunks(document_id: str, data_dir: Path) -> list[Chunk]:
    chunk_dir = data_dir / "chunks" / document_id
    if not chunk_dir.exists():
        return []

    chunks = []
    for path in sorted(chunk_dir.glob("chunk_*.json")):
        with open(path) as f:
            chunks.append(Chunk(**json.load(f)))
    return chunks
