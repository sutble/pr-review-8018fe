from pydantic import BaseModel, Field


class Chunk(BaseModel):
    document_id: str
    chunk_id: str
    chunk_index: int
    section: str = ""
    page_start: int
    page_end: int
    token_count: int = 0
    char_count: int = 0
    text: str
    prev_chunk: str | None = None
    next_chunk: str | None = None


class ChunkingResult(BaseModel):
    document_id: str
    strategy: str
    chunk_size: int
    overlap: int
    chunks: list[Chunk] = Field(default_factory=list)
    total_chunks: int = 0
