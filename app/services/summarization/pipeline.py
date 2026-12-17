import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.services.chunking.models import Chunk, ChunkingResult
from app.services.summarization.llm_client import LLMClient, LLMUsage

logger = logging.getLogger(__name__)
from app.services.summarization.models import (
    ChunkSummary,
    SectionSummary,
    SummarizationResult,
)
from app.services.summarization.prompts import (
    CHUNK_SUMMARY_SYSTEM,
    CHUNK_SUMMARY_USER,
    DOCUMENT_REDUCE_SYSTEM,
    DOCUMENT_REDUCE_USER,
    PROMPT_VERSION,
    SECTION_REDUCE_SYSTEM,
    SECTION_REDUCE_USER,
)


class SummarizationPipeline:
    def __init__(self, llm: LLMClient, temperature: float = 0.3, max_tokens: int = 2048):
        self.llm = llm
        self.temperature = temperature
        self.max_tokens = max_tokens

    def run(self, chunking_result: ChunkingResult, model_name: str = "") -> SummarizationResult:
        usage = LLMUsage()

        chunk_summaries = self._map_chunks(chunking_result.chunks, usage)
        section_summaries = self._reduce_sections(chunk_summaries, usage)
        final_summary = self._reduce_document(
            chunking_result.document_id, section_summaries, usage
        )

        return SummarizationResult(
            document_id=chunking_result.document_id,
            model=model_name,
            prompt_version=PROMPT_VERSION,
            chunk_strategy=chunking_result.strategy,
            chunk_size=chunking_result.chunk_size,
            overlap=chunking_result.overlap,
            summary=final_summary,
            chunk_summaries=chunk_summaries,
            section_summaries=section_summaries,
            total_chunks=chunking_result.total_chunks,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            latency_ms=usage.latency_ms,
            llm_calls=usage.calls,
        )

    def _map_chunks(self, chunks: list[Chunk], usage: LLMUsage) -> list[ChunkSummary]:
        with ThreadPoolExecutor() as executor:
            futures = {
                executor.submit(self._summarize_single_chunk, chunk, usage): chunk
                for chunk in chunks
            }

            summaries = []
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result:
                        summaries.append(result)
                except Exception as e:
                    logger.warning("Chunk summarization failed: %s", e)

        return summaries

    def _summarize_single_chunk(self, chunk: Chunk, usage: LLMUsage) -> ChunkSummary:
        user_prompt = CHUNK_SUMMARY_USER.format(
            section=chunk.section or "General",
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            text=chunk.text,
        )
        response = self.llm.complete(
            CHUNK_SUMMARY_SYSTEM, user_prompt, self.temperature, self.max_tokens
        )
        usage.add(response)

        return ChunkSummary(
            chunk_id=chunk.chunk_id,
            section=chunk.section,
            summary=response.text,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )

    def _reduce_sections(
        self, chunk_summaries: list[ChunkSummary], usage: LLMUsage
    ) -> list[SectionSummary]:
        grouped = {}
        for cs in chunk_summaries:
            key = cs.section or "General"
            grouped.setdefault(key, []).append(cs)

        section_summaries = []
        for section, summaries in grouped.items():
            if len(summaries) == 1:
                section_summaries.append(SectionSummary(
                    section=section,
                    summary=summaries[0].summary,
                    chunk_count=1,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0,
                ))
                continue

            numbered = "\n\n".join(
                f"[Chunk {i + 1}]\n{cs.summary}" for i, cs in enumerate(summaries)
            )
            user_prompt = SECTION_REDUCE_USER.format(
                section=section, chunk_summaries=numbered
            )
            response = self.llm.complete(
                SECTION_REDUCE_SYSTEM, user_prompt, self.temperature, self.max_tokens
            )
            usage.add(response)

            section_summaries.append(SectionSummary(
                section=section,
                summary=response.text,
                chunk_count=len(summaries),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
            ))
        return section_summaries

    def _reduce_document(
        self,
        document_id: str,
        section_summaries: list[SectionSummary],
        usage: LLMUsage,
    ) -> str:
        numbered = "\n\n".join(
            f"[{ss.section}]\n{ss.summary}" for ss in section_summaries
        )
        user_prompt = DOCUMENT_REDUCE_USER.format(
            document_id=document_id, section_summaries=numbered
        )
        response = self.llm.complete(
            DOCUMENT_REDUCE_SYSTEM, user_prompt, self.temperature, self.max_tokens
        )
        usage.add(response)
        return response.text
