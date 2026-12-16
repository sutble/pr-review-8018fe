from pydantic import BaseModel, Field

from app.services.evaluation.models import EvalRunResult


class ExperimentConfig(BaseModel):
    name: str = ""
    document_id: str = ""
    file_path: str = ""
    configs: list["ChunkConfig"] = Field(default_factory=list)


class ChunkConfig(BaseModel):
    strategy: str = "structure_aware"
    chunk_size: int = 1200
    overlap: int = 150

    @property
    def label(self) -> str:
        return f"{self.strategy}_cs{self.chunk_size}_ol{self.overlap}"


class ExperimentResult(BaseModel):
    name: str
    document_id: str
    runs: list[EvalRunResult] = Field(default_factory=list)
    total_configs: int = 0
    total_cases: int = 0
