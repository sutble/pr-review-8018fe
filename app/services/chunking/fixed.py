from app.config import ChunkingSettings
from app.models.document import ParsedDocument
from app.services.chunking.base import Chunker
from app.services.chunking.models import Chunk, ChunkingResult
from app.services.chunking.splitter import split_text
from app.services.chunking.token_counter import count_tokens


class FixedChunker(Chunker):
    def __init__(self, settings: ChunkingSettings):
        super().__init__(settings)

    def chunk(self, document: ParsedDocument) -> ChunkingResult:
        full_text = "\n\n".join(
            page.text for page in document.pages if page.text.strip()
        )

        char_target = self.settings.chunk_size * 4
        char_overlap = self.settings.overlap * 4

        text_pieces = split_text(full_text, char_target, char_overlap)

        chunks: list[Chunk] = []
        for i, text in enumerate(text_pieces):
            chunk_id = f"{document.document_id}-{i + 1:04d}"
            page_start, page_end = self._find_page_range(document, text)

            chunks.append(Chunk(
                document_id=document.document_id,
                chunk_id=chunk_id,
                chunk_index=i,
                page_start=page_start,
                page_end=page_end,
                token_count=count_tokens(text),
                char_count=len(text),
                text=text,
            ))

        self._link_chunks(chunks)

        return ChunkingResult(
            document_id=document.document_id,
            strategy="fixed",
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.overlap,
            chunks=chunks,
            total_chunks=len(chunks),
        )

    def _find_page_range(self, document: ParsedDocument, text: str) -> tuple[int, int]:
        snippet = text[:200]
        page_start = 1
        page_end = 1
        for page in document.pages:
            if snippet in page.text:
                page_start = page.page_number
                break
        for page in reversed(document.pages):
            if text[-200:] in page.text:
                page_end = page.page_number
                break
        page_end = max(page_end, page_start)
        return page_start, page_end

    def _link_chunks(self, chunks: list[Chunk]) -> None:
        for i, chunk in enumerate(chunks):
            if i > 0:
                chunk.prev_chunk = chunks[i - 1].chunk_id
            if i < len(chunks) - 1:
                chunk.next_chunk = chunks[i + 1].chunk_id
