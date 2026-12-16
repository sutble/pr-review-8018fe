import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.evaluation.models import EvalCase, EvalRunResult

client = TestClient(app)


@pytest.fixture
def evals_with_cases(tmp_path, monkeypatch):
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    case = EvalCase(
        case_id="test-case",
        document_id="test-doc",
        task="executive",
        reference_points=["Framework is voluntary", "Developed by NIST"],
    )
    with open(cases_dir / "test.json", "w") as f:
        json.dump(case.model_dump(), f)

    monkeypatch.setattr(
        "app.api.routes.EvaluationService.__init__",
        lambda self, evals_dir: setattr(self, "evals_dir", tmp_path) or None,
    )
    return tmp_path


@pytest.fixture
def evals_with_runs(evals_with_cases):
    runs_dir = evals_with_cases / "results" / "runs"
    runs_dir.mkdir(parents=True)
    run = EvalRunResult(
        case_id="test-case",
        document_id="test-doc",
        task="executive",
        chunk_strategy="structure_aware",
        chunk_size=1200,
        overlap=150,
        model="test-model",
        coverage_score=0.75,
        covered_count=3,
        total_reference_points=4,
        compression_ratio=15.2,
        input_tokens=5000,
        output_tokens=500,
        latency_ms=3000,
        llm_calls=7,
    )
    with open(runs_dir / "run-001.json", "w") as f:
        json.dump(run.model_dump(), f)

    from unittest.mock import patch
    with patch("app.api.routes.load_runs", return_value=[run]):
        pass

    return evals_with_cases, run


class TestCasesEndpoint:
    def test_list_cases(self, evals_with_cases):
        response = client.get("/cases")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["cases"][0]["case_id"] == "test-case"

    def test_list_cases_filter_by_document(self, evals_with_cases):
        response = client.get("/cases?document_id=test-doc")
        assert response.status_code == 200
        assert response.json()["total"] == 1

    def test_list_cases_filter_no_match(self, evals_with_cases):
        response = client.get("/cases?document_id=nonexistent")
        assert response.status_code == 200
        assert response.json()["total"] == 0


class TestResultsEndpoint:
    def test_list_results_empty(self, monkeypatch):
        monkeypatch.setattr("app.api.routes.load_runs", lambda evals_dir: [])
        response = client.get("/results")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["runs"] == []

    def test_list_results_with_data(self, monkeypatch):
        run = EvalRunResult(
            case_id="test-case",
            document_id="test-doc",
            task="executive",
            chunk_strategy="fixed",
            coverage_score=0.5,
        )
        monkeypatch.setattr("app.api.routes.load_runs", lambda evals_dir: [run])
        response = client.get("/results")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert data["runs"][0]["case_id"] == "test-case"


class TestComparisonEndpoint:
    def test_comparison_no_runs(self, monkeypatch):
        monkeypatch.setattr("app.api.routes.load_runs", lambda evals_dir: [])
        response = client.get("/results/comparison")
        assert response.status_code == 404

    def test_comparison_csv(self, monkeypatch, tmp_path):
        run = EvalRunResult(
            case_id="test-case",
            document_id="test-doc",
            task="executive",
            chunk_strategy="fixed",
            chunk_size=800,
            overlap=100,
            coverage_score=0.5,
            covered_count=2,
            total_reference_points=4,
            compression_ratio=10.0,
            input_tokens=1000,
            output_tokens=200,
            llm_calls=5,
            latency_ms=2000,
        )
        monkeypatch.setattr("app.api.routes.load_runs", lambda evals_dir: [run])
        monkeypatch.setattr(
            "app.api.routes.generate_comparison_csv",
            lambda evals_dir: _write_csv(tmp_path, run),
        )
        response = client.get("/results/comparison")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "case_id" in response.text
        assert "fixed" in response.text


def _write_csv(tmp_path, run):
    csv_path = tmp_path / "comparison.csv"
    csv_path.write_text(
        "case_id,strategy,chunk_size,overlap,model,prompt_version,coverage,covered,total_refs,"
        "compression,input_tokens,output_tokens,llm_calls,latency_ms\n"
        f"{run.case_id},{run.chunk_strategy},{run.chunk_size},{run.overlap},"
        f"{run.model},{run.prompt_version},{run.coverage_score:.2f},{run.covered_count},"
        f"{run.total_reference_points},{run.compression_ratio:.1f},{run.input_tokens},"
        f"{run.output_tokens},{run.llm_calls},{run.latency_ms}\n"
    )
    return csv_path
