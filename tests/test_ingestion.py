import json
from pathlib import Path

import pytest

from app.services.ingestion.service import IngestionService
from app.services.parsing.pymupdf_parser import PyMuPDFParser

NIST_PDF = Path("data/documents/NIST.AI.100-1.pdf")


@pytest.fixture
def tmp_data_dir(tmp_path):
    (tmp_path / "documents").mkdir()
    return tmp_path


@pytest.fixture
def service(tmp_data_dir):
    return IngestionService(data_dir=tmp_data_dir, parser=PyMuPDFParser())


@pytest.mark.skipif(not NIST_PDF.exists(), reason="NIST PDF not present")
class TestIngestionService:
    def test_ingest_returns_metadata_and_parsed(self, service):
        metadata, parsed = service.ingest(NIST_PDF, document_id="nist-ai-rmf")
        assert metadata.document_id == "nist-ai-rmf"
        assert metadata.filename == "NIST.AI.100-1.pdf"
        assert metadata.page_count == 48
        assert parsed.page_count == 48

    def test_ingest_saves_metadata_json(self, service, tmp_data_dir):
        service.ingest(NIST_PDF, document_id="nist-ai-rmf")
        meta_path = tmp_data_dir / "documents" / "nist-ai-rmf.metadata.json"
        assert meta_path.exists()
        with open(meta_path) as f:
            data = json.load(f)
        assert data["document_id"] == "nist-ai-rmf"
        assert data["page_count"] == 48

    def test_ingest_copies_pdf(self, service, tmp_data_dir):
        service.ingest(NIST_PDF, document_id="nist-ai-rmf")
        assert (tmp_data_dir / "documents" / "NIST.AI.100-1.pdf").exists()

    def test_ingest_auto_generates_document_id(self, service):
        metadata, _ = service.ingest(NIST_PDF)
        assert metadata.document_id == "nist-ai-100-1"

    def test_ingest_with_source(self, service):
        metadata, _ = service.ingest(NIST_PDF, document_id="nist-ai-rmf", source="NIST")
        assert metadata.source == "NIST"

    def test_ingest_records_timestamp(self, service):
        metadata, _ = service.ingest(NIST_PDF, document_id="nist-ai-rmf")
        assert metadata.ingested_at is not None
        assert "T" in metadata.ingested_at
