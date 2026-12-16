import json
import re
import shutil
from pathlib import Path

import pymupdf

from app.models.document import DocumentMetadata, ParsedDocument
from app.services.parsing.base import DocumentParser


class IngestionService:
    def __init__(self, data_dir: Path, parser: DocumentParser):
        self.data_dir = data_dir
        self.parser = parser

    def ingest(
        self,
        file_path: Path,
        document_id: str | None = None,
        source: str = "",
    ) -> tuple[DocumentMetadata, ParsedDocument]:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if document_id is None:
            document_id = self._generate_document_id(file_path.stem)

        docs_dir = self.data_dir / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)
        dest = docs_dir / file_path.name
        if dest.resolve() != file_path.resolve():
            shutil.copy2(file_path, dest)

        parsed = self.parser.parse(file_path, document_id)

        doc = pymupdf.open(file_path)
        title = doc.metadata.get("title", "")
        author = doc.metadata.get("author", "")
        doc.close()

        metadata = DocumentMetadata(
            document_id=document_id,
            filename=file_path.name,
            page_count=parsed.page_count,
            source=source,
            title=title,
            author=author,
        )

        self._save_metadata(metadata)

        return metadata, parsed

    def _generate_document_id(self, stem: str) -> str:
        doc_id = stem.lower()
        doc_id = re.sub(r"[^a-z0-9]+", "-", doc_id)
        return doc_id.strip("-")

    def _save_metadata(self, metadata: DocumentMetadata) -> None:
        meta_dir = self.data_dir / "documents"
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta_path = meta_dir / f"{metadata.document_id}.metadata.json"
        with open(meta_path, "w") as f:
            json.dump(metadata.model_dump(), f, indent=2)
