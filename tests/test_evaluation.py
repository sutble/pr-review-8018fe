import json

from app.services.evaluation.embedding_client import EmbeddingClient, cosine_similarity
from app.services.evaluation.models import EvalCase
from app.services.evaluation.service import EvaluationService, _parse_judge_response
from app.services.evaluation.storage import generate_comparison_csv, load_runs, save_run
from app.services.summarization.llm_client import LLMClient, LLMResponse
from app.services.summarization.models import SummarizationResult


class FakeEmbeddingClient(EmbeddingClient):
    """Returns unit vectors along successive axes — texts at the same index are identical,
    texts at different indices are orthogonal (cosine similarity = 0)."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        dim = max(len(texts), 8)
        embeddings = []
        for i, text in enumerate(texts):
            vec = [0.0] * dim
            vec[i % dim] = 1.0
            embeddings.append(vec)
        return embeddings


class HighSimilarityEmbeddingClient(EmbeddingClient):
    """Returns the same vector for all texts — cosine similarity always 1.0."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0]] * len(texts)


class FakeLLMClient(LLMClient):
    """Returns a fixed verdict for every call."""

    def __init__(self, answer: str = "YES — covered"):
        self._answer = answer

    def complete(self, system_prompt: str, user_prompt: str, temperature: float = 0.3, max_tokens: int = 2048) -> LLMResponse:
        return LLMResponse(text=self._answer)


def _make_case(**overrides) -> EvalCase:
    defaults = {
        "case_id": "test-case",
        "document_id": "test-doc",
        "task": "executive",
        "reference_points": [
            "AI Risk Management Framework is voluntary",
            "Developed by NIST",
            "Four core functions are Govern Map Measure Manage",
        ],
    }
    defaults.update(overrides)
    return EvalCase(**defaults)


def _make_summary_result(**overrides) -> SummarizationResult:
    defaults = {
        "document_id": "test-doc",
        "model": "test-model",
        "prompt_version": "v1",
        "chunk_strategy": "structure_aware",
        "chunk_size": 1200,
        "overlap": 150,
        "summary": (
            "The AI Risk Management Framework is a voluntary framework developed by NIST. "
            "It includes four core functions: Govern, Map, Measure, and Manage. "
            "The framework addresses risks to individuals and organizations."
        ),
        "total_chunks": 5,
        "input_tokens": 5000,
        "output_tokens": 500,
        "latency_ms": 3000,
        "llm_calls": 7,
    }
    defaults.update(overrides)
    return SummarizationResult(**defaults)


class TestEvaluationService:
    def test_coverage_all_covered(self):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score > 0.0
        assert run.covered_count > 0

    def test_coverage_none_covered(self):
        case = _make_case(reference_points=[
            "Quantum computing applications in healthcare",
            "Blockchain decentralized autonomous organizations",
        ])
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 0.0
        assert run.covered_count == 0

    def test_compression_ratio(self):
        case = _make_case()
        result = _make_summary_result()
        source_text = "x" * 10000
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text=source_text)

        assert run.compression_ratio > 1.0
        assert run.source_chars == 10000
        assert run.summary_chars == len(result.summary)

    def test_metrics_forwarded(self):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 1000)

        assert run.input_tokens == 5000
        assert run.output_tokens == 500
        assert run.latency_ms == 3000
        assert run.llm_calls == 7
        assert run.chunk_strategy == "structure_aware"
        assert run.model == "test-model"

    def test_reference_results_detail(self):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 1000)

        assert len(run.reference_results) == 3
        for rr in run.reference_results:
            assert rr.reference_point
            assert isinstance(rr.covered, bool)

    def test_human_review_defaults_null(self):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 1000)

        assert run.human_review.faithful is None
        assert run.human_review.major_omission is None

    def test_empty_summary_zero_compression(self):
        case = _make_case()
        result = _make_summary_result(summary="")
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 1000)

        assert run.compression_ratio == 0.0


class TestEvalCaseLoading:
    def test_load_cases_from_dir(self, tmp_path):
        cases_dir = tmp_path / "cases"
        cases_dir.mkdir()
        case = _make_case()
        with open(cases_dir / "test.json", "w") as f:
            json.dump(case.model_dump(), f)

        service = EvaluationService(evals_dir=tmp_path)
        loaded = service.load_cases()
        assert len(loaded) == 1
        assert loaded[0].case_id == "test-case"

    def test_load_cases_filters_by_document(self, tmp_path):
        cases_dir = tmp_path / "cases"
        cases_dir.mkdir()

        for doc_id in ["doc-a", "doc-b"]:
            case = _make_case(case_id=f"case-{doc_id}", document_id=doc_id)
            with open(cases_dir / f"{doc_id}.json", "w") as f:
                json.dump(case.model_dump(), f)

        service = EvaluationService(evals_dir=tmp_path)
        loaded = service.load_cases(document_id="doc-a")
        assert len(loaded) == 1
        assert loaded[0].document_id == "doc-a"

    def test_load_cases_empty_dir(self, tmp_path):
        service = EvaluationService(evals_dir=tmp_path)
        loaded = service.load_cases()
        assert loaded == []


class TestEvalStorage:
    def test_save_and_load_run(self, tmp_path):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 1000)

        path = save_run(run, tmp_path)
        assert path.exists()

        loaded = load_runs(tmp_path)
        assert len(loaded) == 1
        assert loaded[0].case_id == "test-case"

    def test_sequential_run_numbering(self, tmp_path):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None)
        run = service.evaluate(case, result, source_text="x" * 1000)

        p1 = save_run(run, tmp_path)
        p2 = save_run(run, tmp_path)
        assert "run-001" in p1.name
        assert "run-002" in p2.name

    def test_generate_comparison_csv(self, tmp_path):
        case = _make_case()
        service = EvaluationService(evals_dir=None)

        for strategy in ["fixed", "structure_aware"]:
            result = _make_summary_result(chunk_strategy=strategy)
            run = service.evaluate(case, result, source_text="x" * 1000)
            save_run(run, tmp_path)

        csv_path = generate_comparison_csv(tmp_path)
        assert csv_path.exists()

        with open(csv_path) as f:
            lines = f.readlines()
        assert len(lines) == 3  # header + 2 data rows
        assert "fixed" in lines[1]
        assert "structure_aware" in lines[2]

    def test_load_runs_empty(self, tmp_path):
        loaded = load_runs(tmp_path)
        assert loaded == []


class TestCosineUtility:
    def test_identical_vectors(self):
        assert cosine_similarity([1, 0, 0], [1, 0, 0]) == 1.0

    def test_orthogonal_vectors(self):
        assert cosine_similarity([1, 0, 0], [0, 1, 0]) == 0.0

    def test_opposite_vectors(self):
        assert cosine_similarity([1, 0], [-1, 0]) == -1.0

    def test_zero_vector(self):
        assert cosine_similarity([0, 0], [1, 0]) == 0.0


class TestSemanticCoverage:
    def test_all_covered_with_high_similarity(self):
        client = HighSimilarityEmbeddingClient()
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None, embedding_client=client)
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 1.0
        assert run.covered_count == 3
        for rr in run.reference_results:
            assert rr.covered
            assert rr.similarity_score == 1.0
            assert rr.matched_text != ""

    def test_none_covered_with_orthogonal_embeddings(self):
        client = FakeEmbeddingClient()
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None, embedding_client=client)
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 0.0
        assert run.covered_count == 0
        for rr in run.reference_results:
            assert not rr.covered
            assert rr.similarity_score < 0.75
            assert rr.matched_text == ""

    def test_empty_summary_semantic(self):
        client = HighSimilarityEmbeddingClient()
        case = _make_case()
        result = _make_summary_result(summary="")
        service = EvaluationService(evals_dir=None, embedding_client=client)
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 0.0

    def test_fallback_to_keyword_when_no_client(self):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None, embedding_client=None)
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score > 0.0
        for rr in run.reference_results:
            assert rr.similarity_score == 0.0

    def test_similarity_score_populated(self):
        client = HighSimilarityEmbeddingClient()
        case = _make_case(reference_points=["single test point"])
        result = _make_summary_result()
        service = EvaluationService(evals_dir=None, embedding_client=client)
        run = service.evaluate(case, result, source_text="x" * 1000)

        assert len(run.reference_results) == 1
        rr = run.reference_results[0]
        assert rr.similarity_score == 1.0
        assert rr.covered


class TestLLMJudge:
    def test_all_covered_with_yes_judge(self):
        embedding_client = HighSimilarityEmbeddingClient()
        llm_client = FakeLLMClient("YES — The summary covers this point.")
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(
            evals_dir=None, embedding_client=embedding_client, llm_client=llm_client,
        )
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 1.0
        for rr in run.reference_results:
            assert rr.covered
            assert rr.llm_verdict is True
            assert rr.llm_reason != ""
            assert rr.similarity_score > 0.0

    def test_none_covered_with_no_judge(self):
        embedding_client = HighSimilarityEmbeddingClient()
        llm_client = FakeLLMClient("NO — The summary does not cover this.")
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(
            evals_dir=None, embedding_client=embedding_client, llm_client=llm_client,
        )
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 0.0
        for rr in run.reference_results:
            assert not rr.covered
            assert rr.llm_verdict is False
            assert rr.similarity_score > 0.0

    def test_llm_verdict_overrides_embedding(self):
        embedding_client = HighSimilarityEmbeddingClient()
        llm_client = FakeLLMClient("NO — Not covered despite similar wording.")
        case = _make_case(reference_points=["single point"])
        result = _make_summary_result()
        service = EvaluationService(
            evals_dir=None, embedding_client=embedding_client, llm_client=llm_client,
        )
        run = service.evaluate(case, result, source_text="x" * 1000)

        rr = run.reference_results[0]
        assert rr.similarity_score == 1.0
        assert rr.llm_verdict is False
        assert not rr.covered

    def test_fallback_to_embedding_when_no_judge(self):
        embedding_client = HighSimilarityEmbeddingClient()
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(
            evals_dir=None, embedding_client=embedding_client, llm_client=None,
        )
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score == 1.0
        for rr in run.reference_results:
            assert rr.llm_verdict is None
            assert rr.llm_reason == ""

    def test_fallback_to_keyword_when_no_clients(self):
        case = _make_case()
        result = _make_summary_result()
        service = EvaluationService(
            evals_dir=None, embedding_client=None, llm_client=None,
        )
        run = service.evaluate(case, result, source_text="x" * 10000)

        assert run.coverage_score > 0.0
        for rr in run.reference_results:
            assert rr.llm_verdict is None
            assert rr.similarity_score == 0.0


class TestParseJudgeResponse:
    def test_yes_with_dash(self):
        verdict, reason = _parse_judge_response("YES — The summary mentions it.")
        assert verdict is True
        assert reason == "The summary mentions it."

    def test_no_with_dash(self):
        verdict, reason = _parse_judge_response("NO — Not discussed.")
        assert verdict is False
        assert reason == "Not discussed."

    def test_yes_lowercase_start(self):
        verdict, _reason = _parse_judge_response("Yes, it is covered.")
        assert verdict is True

    def test_no_with_colon(self):
        verdict, reason = _parse_judge_response("NO: Missing entirely.")
        assert verdict is False
        assert reason == "Missing entirely."

    def test_unparseable_defaults_to_no(self):
        verdict, reason = _parse_judge_response("I'm not sure about this one.")
        assert verdict is False
        assert reason == "I'm not sure about this one."
