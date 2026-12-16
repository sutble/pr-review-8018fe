import json
import logging
from pathlib import Path

from app.config import ChunkingSettings
from app.services.chunking.fixed import FixedChunker
from app.services.chunking.storage import save_chunks
from app.services.chunking.structure_aware import StructureAwareChunker
from app.services.evaluation.embedding_client import EmbeddingClient
from app.services.evaluation.models import EvalRunResult
from app.services.evaluation.service import EvaluationService
from app.services.evaluation.storage import generate_comparison_csv, save_run
from app.services.experiment.models import ExperimentConfig, ExperimentResult
from app.services.parsing.pymupdf_parser import PyMuPDFParser
from app.services.summarization.llm_client import LLMClient
from app.services.summarization.pipeline import SummarizationPipeline
from app.services.summarization.storage import save_final, save_intermediate

logger = logging.getLogger(__name__)


class ExperimentRunner:
    def __init__(
        self,
        llm: LLMClient,
        data_dir: Path,
        evals_dir: Path,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        model_name: str = "",
        embedding_client: EmbeddingClient | None = None,
        judge_llm: LLMClient | None = None,
    ):
        self.llm = llm
        self.data_dir = data_dir
        self.evals_dir = evals_dir
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.model_name = model_name
        self.eval_service = EvaluationService(
            evals_dir=evals_dir,
            embedding_client=embedding_client,
            llm_client=judge_llm,
        )

    def run(self, config: ExperimentConfig) -> ExperimentResult:
        file_path = Path(config.file_path)
        parser = PyMuPDFParser()
        parsed = parser.parse(file_path, config.document_id)
        source_text = "\n".join(p.text for p in parsed.pages)

        cases = self.eval_service.load_cases(document_id=config.document_id)
        logger.info(
            "Experiment '%s': %d configs x %d eval cases",
            config.name, len(config.configs), len(cases),
        )

        all_runs: list[EvalRunResult] = []

        for i, chunk_config in enumerate(config.configs, 1):
            logger.info(
                "[%d/%d] Running %s", i, len(config.configs), chunk_config.label,
            )

            chunk_settings = ChunkingSettings(
                strategy=chunk_config.strategy,
                chunk_size=chunk_config.chunk_size,
                overlap=chunk_config.overlap,
            )

            if chunk_config.strategy == "fixed":
                chunker = FixedChunker(chunk_settings)
            else:
                chunker = StructureAwareChunker(chunk_settings)

            chunking_result = chunker.chunk(parsed)
            save_chunks(chunking_result, self.data_dir)

            pipeline = SummarizationPipeline(
                llm=self.llm,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            summary_result = pipeline.run(chunking_result, model_name=self.model_name)

            save_intermediate(summary_result, self.data_dir)
            save_final(summary_result, self.data_dir)

            for case in cases:
                run_result = self.eval_service.evaluate(case, summary_result, source_text)
                save_run(run_result, self.evals_dir)
                all_runs.append(run_result)

                logger.info(
                    "  case=%s coverage=%.0f%% compression=%.1fx tokens=%d+%d latency=%dms",
                    case.case_id,
                    run_result.coverage_score * 100,
                    run_result.compression_ratio,
                    run_result.input_tokens,
                    run_result.output_tokens,
                    run_result.latency_ms,
                )

        generate_comparison_csv(self.evals_dir)
        logger.info("Comparison CSV written to %s", self.evals_dir / "results" / "comparison.csv")

        return ExperimentResult(
            name=config.name,
            document_id=config.document_id,
            runs=all_runs,
            total_configs=len(config.configs),
            total_cases=len(cases),
        )


def load_experiment_config(path: Path) -> ExperimentConfig:
    with open(path) as f:
        data = json.load(f)
    return ExperimentConfig(**data)
