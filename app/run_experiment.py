import logging
import sys
from pathlib import Path

from app.config import load_settings
from app.services.experiment.runner import ExperimentRunner, load_experiment_config
from app.services.summarization.llm_client import AzureOpenAIClient


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    if len(sys.argv) < 2:
        print("Usage: python -m app.run_experiment <experiment_config.json>")
        sys.exit(1)

    config_path = Path(sys.argv[1])
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        sys.exit(1)

    settings = load_settings()
    experiment_config = load_experiment_config(config_path)

    logger.info("Starting experiment: %s", experiment_config.name)
    logger.info("Document: %s", experiment_config.document_id)
    logger.info("Configs: %d", len(experiment_config.configs))

    llm = AzureOpenAIClient(settings.azure_openai)

    runner = ExperimentRunner(
        llm=llm,
        data_dir=settings.data_dir,
        evals_dir=Path("evals"),
        temperature=settings.summarization.temperature,
        max_tokens=settings.summarization.max_tokens,
        model_name=settings.azure_openai.deployment,
    )

    result = runner.run(experiment_config)

    logger.info("Experiment complete: %d runs across %d configs", len(result.runs), result.total_configs)

    for run in result.runs:
        logger.info(
            "  [%s] %s cs=%d ol=%d → coverage=%.0f%% compression=%.1fx",
            run.case_id,
            run.chunk_strategy,
            run.chunk_size,
            run.overlap,
            run.coverage_score * 100,
            run.compression_ratio,
        )


if __name__ == "__main__":
    main()
