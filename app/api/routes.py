from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.config import ChunkingSettings
from app.models.document import DocumentMetadata
from app.services.chunking.fixed import FixedChunker
from app.services.chunking.storage import save_chunks
from app.services.chunking.structure_aware import StructureAwareChunker
from app.services.evaluation.embedding_client import AzureOpenAIEmbeddingClient
from app.services.evaluation.models import EvalRunResult
from app.services.evaluation.service import EvaluationService
from app.services.evaluation.storage import generate_comparison_csv, load_runs, save_run
from app.services.ingestion.service import IngestionService
from app.services.parsing.pymupdf_parser import PyMuPDFParser
from app.services.summarization.llm_client import AzureOpenAIClient
from app.services.summarization.pipeline import SummarizationPipeline
from app.services.summarization.storage import save_final, save_intermediate

router = APIRouter()


class IngestRequest(BaseModel):
    file_path: str
    document_id: str | None = None
    source: str = ""


class IngestResponse(BaseModel):
    metadata: DocumentMetadata
    page_count: int
    message: str


class SummarizeRequest(BaseModel):
    document_id: str | None = None
    file_path: str | None = None
    chunk_strategy: str = "structure_aware"
    chunk_size: int = 1200
    overlap: int = 150
    summary_type: str = "executive"


class SummarizeResponse(BaseModel):
    document_id: str
    summary: str
    chunk_strategy: str
    total_chunks: int
    input_tokens: int
    output_tokens: int
    latency_ms: int
    llm_calls: int


class EvaluateRequest(BaseModel):
    document_id: str
    file_path: str | None = None
    chunk_strategy: str = "structure_aware"
    chunk_size: int = 1200
    overlap: int = 150


class EvaluateResponse(BaseModel):
    results: list[EvalRunResult]
    cases_evaluated: int


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest, req: Request):
    settings = req.app.state.settings
    path = Path(request.file_path)

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    parser = PyMuPDFParser()
    service = IngestionService(data_dir=settings.data_dir, parser=parser)

    metadata, parsed = service.ingest(
        file_path=path,
        document_id=request.document_id,
        source=request.source,
    )

    return IngestResponse(
        metadata=metadata,
        page_count=parsed.page_count,
        message=f"Ingested {metadata.filename}: {parsed.page_count} pages",
    )


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest, req: Request):
    settings = req.app.state.settings

    if not request.file_path and not request.document_id:
        raise HTTPException(status_code=400, detail="Provide file_path or document_id")

    file_path = _resolve_file_path(request, settings.data_dir)

    parser = PyMuPDFParser()
    doc_id = request.document_id or file_path.stem
    parsed = parser.parse(file_path, doc_id)

    chunk_settings = ChunkingSettings(
        strategy=request.chunk_strategy,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )

    if request.chunk_strategy == "fixed":
        chunker = FixedChunker(chunk_settings)
    else:
        chunker = StructureAwareChunker(chunk_settings)

    chunking_result = chunker.chunk(parsed)
    save_chunks(chunking_result, settings.data_dir)

    llm = AzureOpenAIClient(settings.azure_openai)
    pipeline = SummarizationPipeline(
        llm=llm,
        temperature=settings.summarization.temperature,
        max_tokens=settings.summarization.max_tokens,
    )

    result = pipeline.run(chunking_result, model_name=settings.azure_openai.deployment)

    save_intermediate(result, settings.data_dir)
    save_final(result, settings.data_dir)

    return SummarizeResponse(
        document_id=result.document_id,
        summary=result.summary,
        chunk_strategy=result.chunk_strategy,
        total_chunks=result.total_chunks,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=result.latency_ms,
        llm_calls=result.llm_calls,
    )


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(request: EvaluateRequest, req: Request):
    settings = req.app.state.settings

    file_path = _resolve_file_path_by_id(request.document_id, request.file_path, settings.data_dir)

    parser = PyMuPDFParser()
    parsed = parser.parse(file_path, request.document_id)

    chunk_settings = ChunkingSettings(
        strategy=request.chunk_strategy,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )

    if request.chunk_strategy == "fixed":
        chunker = FixedChunker(chunk_settings)
    else:
        chunker = StructureAwareChunker(chunk_settings)

    chunking_result = chunker.chunk(parsed)

    llm = AzureOpenAIClient(settings.azure_openai)
    pipeline = SummarizationPipeline(
        llm=llm,
        temperature=settings.summarization.temperature,
        max_tokens=settings.summarization.max_tokens,
    )
    summary_result = pipeline.run(chunking_result, model_name=settings.azure_openai.deployment)

    source_text = "\n".join(p.text for p in parsed.pages)

    embedding_client = None
    if settings.azure_openai.embeddings_deployment:
        embedding_client = AzureOpenAIEmbeddingClient(settings.azure_openai)

    judge_llm = None
    if settings.azure_openai.judge_deployment:
        judge_settings = settings.azure_openai.model_copy(
            update={"deployment": settings.azure_openai.judge_deployment}
        )
        judge_llm = AzureOpenAIClient(judge_settings)

    eval_service = EvaluationService(
        evals_dir=Path("evals"),
        embedding_client=embedding_client,
        llm_client=judge_llm,
    )
    cases = eval_service.load_cases(document_id=request.document_id)
    if not cases:
        raise HTTPException(status_code=404, detail=f"No eval cases for document: {request.document_id}")

    results = []
    for case in cases:
        run_result = eval_service.evaluate(case, summary_result, source_text)
        save_run(run_result, Path("evals"))
        results.append(run_result)

    return EvaluateResponse(results=results, cases_evaluated=len(results))


@router.get("/cases")
def list_cases(document_id: str | None = None):
    eval_service = EvaluationService(evals_dir=Path("evals"))
    cases = eval_service.load_cases(document_id=document_id)
    return {"cases": [c.model_dump() for c in cases], "total": len(cases)}


@router.get("/results")
def list_results():
    runs = load_runs(Path("evals"))
    return {"runs": [r.model_dump() for r in runs], "total": len(runs)}


@router.get("/results/comparison", response_class=PlainTextResponse)
def comparison_csv():
    evals_dir = Path("evals")
    runs = load_runs(evals_dir)
    if not runs:
        raise HTTPException(status_code=404, detail="No eval runs found")

    csv_path = generate_comparison_csv(evals_dir)
    return csv_path.read_text()


def _resolve_file_path_by_id(document_id: str, file_path: str | None, data_dir: Path) -> Path:
    if file_path:
        path = Path(file_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
        return path

    docs_dir = data_dir / "documents"
    candidates = list(docs_dir.glob("*.pdf"))
    for c in candidates:
        if document_id in c.stem.lower().replace(".", "-"):
            return c

    raise HTTPException(status_code=404, detail=f"No PDF found for document_id: {document_id}")


def _resolve_file_path(request: SummarizeRequest, data_dir: Path) -> Path:
    if request.file_path:
        path = Path(request.file_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
        return path

    docs_dir = data_dir / "documents"
    candidates = list(docs_dir.glob("*.pdf"))
    for c in candidates:
        if request.document_id and request.document_id in c.stem.lower().replace(".", "-"):
            return c

    raise HTTPException(status_code=404, detail=f"No PDF found for document_id: {request.document_id}")
