import re
from pathlib import Path

import pymupdf

from app.models.document import Page, ParsedDocument, TextBlock
from app.services.parsing.base import DocumentParser

HEADING_MIN_SIZE = 14.0
REPEATED_HEADER_PATTERNS = [
    re.compile(r"^NIST AI \d{3}-\d+$"),
    re.compile(r"^AI RMF \d+\.\d+$"),
]


class PyMuPDFParser(DocumentParser):
    def parse(self, file_path: Path, document_id: str) -> ParsedDocument:
        doc = pymupdf.open(str(file_path))
        pages = []
        try:
            for page_num in range(len(doc)):
                page = self._parse_page(doc[page_num], page_num + 1)
                pages.append(page)
        finally:
            doc.close()

        return ParsedDocument(
            document_id=document_id,
            pages=pages,
            page_count=len(pages),
        )

    def _parse_page(self, page: pymupdf.Page, page_number: int) -> Page:
        page_dict = page.get_text("dict")
        blocks: list[TextBlock] = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            block_text = self._extract_block_text(block)
            if not block_text.strip():
                continue

            if self._is_repeated_header(block_text.strip()):
                continue

            max_font_size = self._get_max_font_size(block)
            is_heading = max_font_size >= HEADING_MIN_SIZE

            blocks.append(TextBlock(
                text=block_text,
                is_heading=is_heading,
                font_size=max_font_size,
            ))

        full_text = self._normalize_text("\n\n".join(b.text for b in blocks))

        return Page(
            page_number=page_number,
            text=full_text,
            blocks=blocks,
        )

    def _extract_block_text(self, block: dict) -> str:
        lines = []
        for line in block.get("lines", []):
            spans_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if spans_text.strip():
                lines.append(spans_text)
        return " ".join(lines)

    def _get_max_font_size(self, block: dict) -> float:
        max_size = 0.0
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                size = span.get("size", 0.0)
                max_size = max(max_size, size)
        return max_size

    def _is_repeated_header(self, text: str) -> bool:
        return any(p.match(text) for p in REPEATED_HEADER_PATTERNS)

    def _normalize_text(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
