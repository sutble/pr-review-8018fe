import json

from app.models.document import Page, ParsedDocument, TextBlock
from app.services.evaluation.models import EvalCase
from app.services.experiment.models import ChunkConfig, ExperimentConfig
from app.services.experiment.runner import ExperimentRunner, load_experiment_config
from app.services.summarization.llm_client import LLMClient, LLMResponse


class FakeLLM(LLMClient):
    def __init__(self):
        self.calls: list[dict] = []

    def complete(self, system_prompt, user_prompt, temperature=0.3, max_tokens=2048):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        return LLMResponse(
            text="The AI Risk Management Framework is voluntary. Developed by NIST. "
            "Core functions: Govern, Map, Measure, Manage. "
            "Addresses risks to individuals and organizations.",
            input_tokens=len(user_prompt) // 4,
            output_tokens=30,
            latency_ms=50,
        )


def _make_parsed_pdf(tmp_path):
    pdf_path = tmp_path / "data" / "documents" / "test-doc.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(b"%PDF-1.4 fake")

    doc_text = (
        "The AI Risk Management Framework (AI RMF) is a voluntary framework "
        "developed by NIST for managing AI risks. "
        "It has four core functions: Govern, Map, Measure, and Manage. "
    ) * 20

    return pdf_path, doc_text


def _make_eval_case(evals_dir):
    cases_dir = evals_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    case = EvalCase(
        case_id="test-case",
        document_id="test-doc",
        task="executive",
        reference_points=[
            "AI Risk Management Framework is voluntary",
            "Developed by NIST",
            "Four core functions Govern Map Measure Manage",
        ],
    )
    with open(cases_dir / "test.json", "w") as f:
        json.dump(case.model_dump(), f)


class TestChunkConfig:
    def test_label(self):
        cfg = ChunkConfig(strategy="fixed", chunk_size=800, overlap=100)
        assert cfg.label == "fixed_cs800_ol100"

    def test_label_structure_aware(self):
        cfg = ChunkConfig(strategy="structure_aware", chunk_size=1200, overlap=150)
        assert cfg.label == "structure_aware_cs1200_ol150"


class TestExperimentConfig:
    def test_load_from_json(self, tmp_path):
        config_data = {
            "name": "test-experiment",
            "document_id": "test-doc",
            "file_path": "data/documents/test.pdf",
            "configs": [
                {"strategy": "fixed", "chunk_size": 800, "overlap": 100},
                {"strategy": "structure_aware", "chunk_size": 1200, "overlap": 150},
            ],
        }
        config_path = tmp_path / "experiment.json"
        with open(config_path, "w") as f:
            json.dump(config_data, f)

        loaded = load_experiment_config(config_path)
        assert loaded.name == "test-experiment"
        assert len(loaded.configs) == 2
        assert loaded.configs[0].strategy == "fixed"
        assert loaded.configs[1].chunk_size == 1200


class TestExperimentRunner:
    def _setup(self, tmp_path):
        data_dir = tmp_path / "data"
        evals_dir = tmp_path / "evals"
        data_dir.mkdir(parents=True, exist_ok=True)
        evals_dir.mkdir(parents=True, exist_ok=True)
        _make_eval_case(evals_dir)

        doc_text = (
            "The AI Risk Management Framework (AI RMF) is a voluntary framework "
            "developed by NIST for managing AI risks. It has four core functions: "
            "Govern, Map, Measure, and Manage. "
        ) * 20

        parsed = ParsedDocument(
            document_id="test-doc",
            pages=[
                Page(
                    page_number=1,
                    text=doc_text,
                    blocks=[
                        TextBlock(text="Introduction", is_heading=True, font_size=16.0),
                        TextBlock(text=doc_text, is_heading=False, font_size=11.0),
                    ],
                ),
            ],
            page_count=1,
        )
        return data_dir, evals_dir, parsed

    def test_runs_all_configs(self, tmp_path, monkeypatch):
        data_dir, evals_dir, parsed = self._setup(tmp_path)
        llm = FakeLLM()

        runner = ExperimentRunner(
            llm=llm,
            data_dir=data_dir,
            evals_dir=evals_dir,
            model_name="test-model",
        )

        config = ExperimentConfig(
            name="test-run",
            document_id="test-doc",
            file_path="unused",
            configs=[
                ChunkConfig(strategy="fixed", chunk_size=800, overlap=100),
                ChunkConfig(strategy="structure_aware", chunk_size=1200, overlap=150),
            ],
        )

        monkeypatch.setattr(
            "app.services.experiment.runner.PyMuPDFParser.parse",
            lambda self, path, doc_id: parsed,
        )

        result = runner.run(config)

        assert result.name == "test-run"
        assert result.total_configs == 2
        assert result.total_cases == 1
        assert len(result.runs) == 2  # 2 configs x 1 case

    def test_produces_comparison_csv(self, tmp_path, monkeypatch):
        data_dir, evals_dir, parsed = self._setup(tmp_path)
        llm = FakeLLM()

        runner = ExperimentRunner(
            llm=llm, data_dir=data_dir, evals_dir=evals_dir,
        )

        config = ExperimentConfig(
            name="csv-test",
            document_id="test-doc",
            file_path="unused",
            configs=[
                ChunkConfig(strategy="fixed", chunk_size=800, overlap=100),
            ],
        )

        monkeypatch.setattr(
            "app.services.experiment.runner.PyMuPDFParser.parse",
            lambda self, path, doc_id: parsed,
        )

        runner.run(config)

        csv_path = evals_dir / "results" / "comparison.csv"
        assert csv_path.exists()
        with open(csv_path) as f:
            lines = f.readlines()
        assert len(lines) >= 2  # header + at least 1 data row

    def test_saves_run_json_per_config(self, tmp_path, monkeypatch):
        data_dir, evals_dir, parsed = self._setup(tmp_path)
        llm = FakeLLM()

        runner = ExperimentRunner(
            llm=llm, data_dir=data_dir, evals_dir=evals_dir,
        )

        config = ExperimentConfig(
            name="json-test",
            document_id="test-doc",
            file_path="unused",
            configs=[
                ChunkConfig(strategy="fixed", chunk_size=800, overlap=100),
                ChunkConfig(strategy="structure_aware", chunk_size=1200, overlap=150),
            ],
        )

        monkeypatch.setattr(
            "app.services.experiment.runner.PyMuPDFParser.parse",
            lambda self, path, doc_id: parsed,
        )

        runner.run(config)

        runs_dir = evals_dir / "results" / "runs"
        run_files = list(runs_dir.glob("run-*.json"))
        assert len(run_files) == 2

    def test_coverage_scores_populated(self, tmp_path, monkeypatch):
        data_dir, evals_dir, parsed = self._setup(tmp_path)
        llm = FakeLLM()

        runner = ExperimentRunner(
            llm=llm, data_dir=data_dir, evals_dir=evals_dir,
        )

        config = ExperimentConfig(
            name="coverage-test",
            document_id="test-doc",
            file_path="unused",
            configs=[
                ChunkConfig(strategy="fixed", chunk_size=1200, overlap=150),
            ],
        )

        monkeypatch.setattr(
            "app.services.experiment.runner.PyMuPDFParser.parse",
            lambda self, path, doc_id: parsed,
        )

        result = runner.run(config)

        for run in result.runs:
            assert run.coverage_score > 0.0
            assert run.compression_ratio > 0.0
            assert run.total_reference_points == 3
