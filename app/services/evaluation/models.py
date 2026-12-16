from pydantic import BaseModel, Field


class HumanReview(BaseModel):
    faithful: bool | None = None
    major_omission: str | None = None
    misleading: str | None = None
    notes: str = ""


class EvalCase(BaseModel):
    case_id: str
    document_id: str
    task: str
    reference_points: list[str]
    human_review: HumanReview = Field(default_factory=HumanReview)


class ReferencePointResult(BaseModel):
    reference_point: str
    covered: bool
    matched_text: str = ""
    similarity_score: float = 0.0
    llm_verdict: bool | None = None
    llm_reason: str = ""


class EvalRunResult(BaseModel):
    case_id: str
    document_id: str
    task: str
    chunk_strategy: str = ""
    chunk_size: int = 0
    overlap: int = 0
    model: str = ""
    prompt_version: str = ""
    coverage_score: float = 0.0
    covered_count: int = 0
    total_reference_points: int = 0
    reference_results: list[ReferencePointResult] = Field(default_factory=list)
    compression_ratio: float = 0.0
    source_chars: int = 0
    summary_chars: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    llm_calls: int = 0
    human_review: HumanReview = Field(default_factory=HumanReview)
