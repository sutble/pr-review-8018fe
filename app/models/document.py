from datetime import UTC, datetime

from pydantic import BaseModel, Field


class TextBlock(BaseModel):
    text: str
    is_heading: bool = False
    font_size: float = 0.0


class Page(BaseModel):
    page_number: int
    text: str
    blocks: list[TextBlock] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    document_id: str
    pages: list[Page]
    page_count: int


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    page_count: int
    source: str = ""
    title: str = ""
    author: str = ""
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
