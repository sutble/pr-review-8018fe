from pydantic import BaseModel, Field


class ChunkSummary(BaseModel):
    chunk_id: str
    section: str = ""
    summary: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class SectionSummary(BaseModel):
    section: str
    summary: str
    chunk_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class SummarizationResult(BaseModel):
    document_id: str
    model: str = ""
    prompt_version: str = ""
    chunk_strategy: str = ""
    chunk_size: int = 0
    overlap: int = 0
    summary: str = ""
    chunk_summaries: list[ChunkSummary] = Field(default_factory=list)
    section_summaries: list[SectionSummary] = Field(default_factory=list)
    total_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    llm_calls: int = 0
