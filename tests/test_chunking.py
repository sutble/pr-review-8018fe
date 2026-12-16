from pathlib import Path

import pytest

from app.config import ChunkingSettings
from app.models.document import Page, ParsedDocument, TextBlock
from app.services.chunking.fixed import FixedChunker
from app.services.chunking.storage import load_chunks, save_chunks
from app.services.chunking.structure_aware import StructureAwareChunker
from app.services.parsing.pymupdf_parser import PyMuPDFParser

NIST_PDF = Path("data/documents/NIST.AI.100-1.pdf")


def _make_simple_document() -> ParsedDocument:
    pages = []
    for i in range(5):
        blocks = [
            TextBlock(text=f"Section {i + 1}", is_heading=True, font_size=18.0),
            TextBlock(
                text=f"Content for section {i + 1}. " * 30,
                is_heading=False,
                font_size=12.0,
            ),
        ]
        full_text = "\n\n".join(b.text for b in blocks)
        pages.append(Page(page_number=i + 1, text=full_text, blocks=blocks))

    return ParsedDocument(document_id="test-doc", pages=pages, page_count=5)


class TestFixedChunker:
    def test_produces_chunks(self):
        doc = _make_simple_document()
        settings = ChunkingSettings(strategy="fixed", chunk_size=200, overlap=0)
        result = FixedChunker(settings).chunk(doc)
        assert result.total_chunks > 0
        assert result.strategy == "fixed"

    def test_chunks_have_metadata(self):
        doc = _make_simple_document()
        settings = ChunkingSettings(strategy="fixed", chunk_size=200, overlap=0)
        result = FixedChunker(settings).chunk(doc)
        for chunk in result.chunks:
            assert chunk.document_id == "test-doc"
            assert chunk.chunk_id
            assert chunk.token_count > 0
            assert chunk.char_count > 0
            assert chunk.page_start >= 1
            assert chunk.text.strip()

    def test_chunks_are_linked(self):
        doc = _make_simple_document()
        settings = ChunkingSettings(strategy="fixed", chunk_size=200, overlap=0)
        result = FixedChunker(settings).chunk(doc)
        if len(result.chunks) > 1:
            assert result.chunks[0].prev_chunk is None
            assert result.chunks[0].next_chunk == result.chunks[1].chunk_id
            assert result.chunks[-1].next_chunk is None
            assert result.chunks[-1].prev_chunk == result.chunks[-2].chunk_id

    def test_overlap_produces_larger_chunks(self):
        doc = _make_simple_document()
        no_overlap = FixedChunker(
            ChunkingSettings(strategy="fixed", chunk_size=200, overlap=0)
        ).chunk(doc)
        with_overlap = FixedChunker(
            ChunkingSettings(strategy="fixed", chunk_size=200, overlap=50)
        ).chunk(doc)
        avg_no = sum(c.char_count for c in no_overlap.chunks) / len(no_overlap.chunks)
        avg_with = sum(c.char_count for c in with_overlap.chunks) / len(with_overlap.chunks)
        assert avg_with >= avg_no


class TestStructureAwareChunker:
    def test_produces_chunks(self):
        doc = _make_simple_document()
        settings = ChunkingSettings(strategy="structure_aware", chunk_size=200, overlap=0)
        result = StructureAwareChunker(settings).chunk(doc)
        assert result.total_chunks > 0
        assert result.strategy == "structure_aware"

    def test_chunks_have_section_labels(self):
        doc = _make_simple_document()
        settings = ChunkingSettings(strategy="structure_aware", chunk_size=2000, overlap=0)
        result = StructureAwareChunker(settings).chunk(doc)
        sections = {c.section for c in result.chunks}
        assert len(sections) > 1

    def test_small_section_stays_intact(self):
        pages = [
            Page(
                page_number=1,
                text="Heading\n\nShort content.",
                blocks=[
                    TextBlock(text="Heading", is_heading=True, font_size=18.0),
                    TextBlock(text="Short content.", is_heading=False, font_size=12.0),
                ],
            )
        ]
        doc = ParsedDocument(document_id="small", pages=pages, page_count=1)
        settings = ChunkingSettings(strategy="structure_aware", chunk_size=500, overlap=0)
        result = StructureAwareChunker(settings).chunk(doc)
        assert result.total_chunks == 1
        assert "Short content." in result.chunks[0].text

    def test_large_section_gets_split(self):
        long_text = "This is a long sentence. " * 200
        pages = [
            Page(
                page_number=1,
                text=f"Heading\n\n{long_text}",
                blocks=[
                    TextBlock(text="Heading", is_heading=True, font_size=18.0),
                    TextBlock(text=long_text, is_heading=False, font_size=12.0),
                ],
            )
        ]
        doc = ParsedDocument(document_id="large", pages=pages, page_count=1)
        settings = ChunkingSettings(strategy="structure_aware", chunk_size=200, overlap=0)
        result = StructureAwareChunker(settings).chunk(doc)
        assert result.total_chunks > 1


@pytest.mark.skipif(not NIST_PDF.exists(), reason="NIST PDF not present")
class TestChunkingOnNIST:
    @pytest.fixture
    def parsed_nist(self):
        return PyMuPDFParser().parse(NIST_PDF, "nist-ai-rmf")

    def test_fixed_chunker_nist(self, parsed_nist):
        settings = ChunkingSettings(strategy="fixed", chunk_size=1000, overlap=100)
        result = FixedChunker(settings).chunk(parsed_nist)
        assert result.total_chunks > 5
        for chunk in result.chunks:
            assert chunk.text.strip()
            assert chunk.token_count > 0

    def test_structure_aware_chunker_nist(self, parsed_nist):
        settings = ChunkingSettings(strategy="structure_aware", chunk_size=1200, overlap=150)
        result = StructureAwareChunker(settings).chunk(parsed_nist)
        assert result.total_chunks > 5
        sections = {c.section for c in result.chunks if c.section}
        assert len(sections) > 3


class TestChunkStorage:
    def test_save_and_load(self, tmp_path):
        doc = _make_simple_document()
        settings = ChunkingSettings(strategy="fixed", chunk_size=500, overlap=0)
        result = FixedChunker(settings).chunk(doc)

        save_chunks(result, tmp_path)
        loaded = load_chunks("test-doc", tmp_path)

        assert len(loaded) == len(result.chunks)
        for original, reloaded in zip(result.chunks, loaded):
            assert original.chunk_id == reloaded.chunk_id
            assert original.text == reloaded.text

    def test_load_nonexistent_returns_empty(self, tmp_path):
        loaded = load_chunks("nonexistent", tmp_path)
        assert loaded == []
