import json

from app.services.chunking.models import Chunk, ChunkingResult
from app.services.summarization.llm_client import LLMClient, LLMResponse, LLMUsage
from app.services.summarization.pipeline import SummarizationPipeline
from app.services.summarization.storage import save_final, save_intermediate


class FakeLLM(LLMClient):
    def __init__(self):
        self.calls: list[dict] = []

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.3, max_tokens: int = 2048) -> LLMResponse:
        self.calls.append({"system": system_prompt, "user": user_prompt})
        return LLMResponse(
            text=f"Summary of input ({len(user_prompt)} chars)",
            input_tokens=len(user_prompt) // 4,
            output_tokens=20,
            latency_ms=100,
        )


def _make_chunking_result(num_chunks: int = 3, sections: list[str] | None = None) -> ChunkingResult:
    if sections is None:
        sections = ["Section A", "Section A", "Section B"]
    chunks = []
    for i in range(num_chunks):
        section = sections[i] if i < len(sections) else "General"
        chunks.append(Chunk(
            document_id="test-doc",
            chunk_id=f"test-doc-{i + 1:04d}",
            chunk_index=i,
            section=section,
            page_start=i + 1,
            page_end=i + 1,
            token_count=100,
            char_count=400,
            text=f"Content of chunk {i + 1} in {section}. " * 10,
        ))
    return ChunkingResult(
        document_id="test-doc",
        strategy="structure_aware",
        chunk_size=1200,
        overlap=150,
        chunks=chunks,
        total_chunks=num_chunks,
    )


class TestSummarizationPipeline:
    def test_produces_result(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result())
        assert result.document_id == "test-doc"
        assert result.summary
        assert result.total_chunks == 3

    def test_creates_chunk_summaries(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result())
        assert len(result.chunk_summaries) == 3
        for cs in result.chunk_summaries:
            assert cs.summary

    def test_creates_section_summaries(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result())
        sections = {ss.section for ss in result.section_summaries}
        assert "Section A" in sections
        assert "Section B" in sections

    def test_single_chunk_section_skips_reduce(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        pipeline.run(_make_chunking_result(
            num_chunks=2, sections=["A", "B"]
        ))
        # 2 chunk summaries + 0 section reduces (single chunk each) + 1 doc reduce = 3 calls
        assert len(llm.calls) == 3

    def test_multi_chunk_section_triggers_reduce(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        pipeline.run(_make_chunking_result(
            num_chunks=3, sections=["A", "A", "B"]
        ))
        # 3 chunk summaries + 1 section reduce (A has 2 chunks) + 1 doc reduce = 5 calls
        assert len(llm.calls) == 5

    def test_tracks_token_usage(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result())
        assert result.input_tokens > 0
        assert result.output_tokens > 0
        assert result.latency_ms > 0
        assert result.llm_calls > 0

    def test_records_prompt_version(self):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result(), model_name="test-model")
        assert result.prompt_version == "v1"
        assert result.model == "test-model"


class TestSummarizationStorage:
    def test_save_intermediate(self, tmp_path):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result())

        save_intermediate(result, tmp_path)
        inter_dir = tmp_path / "intermediate" / "test-doc"
        assert inter_dir.exists()
        chunk_files = list(inter_dir.glob("chunk_summary_*.json"))
        assert len(chunk_files) == 3

    def test_save_final(self, tmp_path):
        llm = FakeLLM()
        pipeline = SummarizationPipeline(llm)
        result = pipeline.run(_make_chunking_result())

        path = save_final(result, tmp_path)
        assert path.exists()
        with open(path) as f:
            data = json.load(f)
        assert data["document_id"] == "test-doc"
        assert data["summary"]
        assert "chunk_summaries" not in data


class TestLLMUsage:
    def test_accumulates(self):
        usage = LLMUsage()
        usage.add(LLMResponse(text="a", input_tokens=10, output_tokens=5, latency_ms=100))
        usage.add(LLMResponse(text="b", input_tokens=20, output_tokens=10, latency_ms=200))
        assert usage.input_tokens == 30
        assert usage.output_tokens == 15
        assert usage.latency_ms == 300
        assert usage.calls == 2
