from pathlib import Path

import pytest

from app.services.parsing.pymupdf_parser import PyMuPDFParser

NIST_PDF = Path("data/documents/NIST.AI.100-1.pdf")


@pytest.fixture
def parser():
    return PyMuPDFParser()


@pytest.mark.skipif(not NIST_PDF.exists(), reason="NIST PDF not present")
class TestPyMuPDFParser:
    def test_parse_returns_all_pages(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        assert result.document_id == "nist-ai-rmf"
        assert result.page_count == 48
        assert len(result.pages) == 48

    def test_pages_have_page_numbers(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        page_numbers = [p.page_number for p in result.pages]
        assert page_numbers == list(range(1, 49))

    def test_pages_have_text(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        for page in result.pages[5:]:
            assert len(page.text.strip()) > 0, f"Page {page.page_number} has no text"

    def test_headings_detected(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        all_blocks = [b for p in result.pages for b in p.blocks]
        headings = [b for b in all_blocks if b.is_heading]
        assert len(headings) > 0, "No headings detected"

    def test_repeated_headers_stripped(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        for page in result.pages[5:]:
            for block in page.blocks:
                assert block.text.strip() != "NIST AI 100-1"
                assert block.text.strip() != "AI RMF 1.0"

    def test_executive_summary_found(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        all_text = " ".join(p.text for p in result.pages)
        assert "Executive Summary" in all_text

    def test_whitespace_normalized(self, parser):
        result = parser.parse(NIST_PDF, "nist-ai-rmf")
        for page in result.pages:
            assert "   " not in page.text, f"Page {page.page_number} has excess whitespace"
            assert "\n\n\n" not in page.text, f"Page {page.page_number} has excess newlines"
