from app.config import ChunkingSettings
from app.models.document import ParsedDocument
from app.services.chunking.base import Chunker
from app.services.chunking.models import Chunk, ChunkingResult
from app.services.chunking.splitter import split_text
from app.services.chunking.token_counter import count_tokens


class Section:
    def __init__(self, title: str, page_start: int):
        self.title = title
        self.page_start = page_start
        self.page_end = page_start
        self.texts: list[str] = []

    @property
    def text(self) -> str:
        return "\n\n".join(self.texts)


class StructureAwareChunker(Chunker):
    def __init__(self, settings: ChunkingSettings):
        super().__init__(settings)

    def chunk(self, document: ParsedDocument) -> ChunkingResult:
        sections = self._identify_sections(document)

        char_target = self.settings.chunk_size * 4
        char_overlap = self.settings.overlap * 4

        chunks: list[Chunk] = []
        chunk_index = 0

        for section in sections:
            section_text = section.text
            if not section_text.strip():
                continue

            if len(section_text) <= char_target:
                pieces = [section_text]
            else:
                pieces = split_text(section_text, char_target, char_overlap)

            for text in pieces:
                chunk_id = f"{document.document_id}-{chunk_index + 1:04d}"
                page_start, page_end = self._find_page_range(
                    document, text, section.page_start, section.page_end
                )

                chunks.append(Chunk(
                    document_id=document.document_id,
                    chunk_id=chunk_id,
                    chunk_index=chunk_index,
                    section=section.title,
                    page_start=page_start,
                    page_end=page_end,
                    token_count=count_tokens(text),
                    char_count=len(text),
                    text=text,
                ))
                chunk_index += 1

        self._link_chunks(chunks)

        return ChunkingResult(
            document_id=document.document_id,
            strategy="structure_aware",
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.overlap,
            chunks=chunks,
            total_chunks=len(chunks),
        )

    def _identify_sections(self, document: ParsedDocument) -> list[Section]:
        sections: list[Section] = []
        current = Section(title="", page_start=1)

        for page in document.pages:
            for block in page.blocks:
                if block.is_heading:
                    if current.texts:
                        sections.append(current)
                    current = Section(
                        title=block.text.strip(),
                        page_start=page.page_number,
                    )
                else:
                    if block.text.strip():
                        current.texts.append(block.text.strip())
                        current.page_end = page.page_number

        if current.texts:
            sections.append(current)

        return sections

    def _find_page_range(
        self,
        document: ParsedDocument,
        text: str,
        section_start: int,
        section_end: int,
    ) -> tuple[int, int]:
        snippet = text[:200]
        page_start = section_start
        page_end = section_start

        for page in document.pages:
            if page.page_number < section_start or page.page_number > section_end:
                continue
            if snippet in page.text:
                page_start = page.page_number
                break

        for page in reversed(document.pages):
            if page.page_number < section_start or page.page_number > section_end:
                continue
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
