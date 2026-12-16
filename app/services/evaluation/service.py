import json
import re
from pathlib import Path

from app.services.evaluation.embedding_client import EmbeddingClient, cosine_similarity
from app.services.evaluation.models import (
    EvalCase,
    EvalRunResult,
    ReferencePointResult,
)
from app.services.summarization.llm_client import LLMClient
from app.services.summarization.models import SummarizationResult

SIMILARITY_THRESHOLD = 0.60

JUDGE_SYSTEM_PROMPT = (
    "You are an evaluation judge. Given a summary and a reference point, "
    "determine whether the summary covers the reference point. "
    "Respond with exactly one line: YES or NO followed by a one-sentence reason.\n"
    "Example: YES — The summary mentions the four core functions by name.\n"
    "Example: NO — The summary does not discuss supply chain considerations."
)

JUDGE_USER_PROMPT = (
    "Reference point: {reference_point}\n\n"
    "Summary:\n{summary}\n\n"
    "Does the summary cover the reference point? Answer YES or NO with a brief reason."
)


class EvaluationService:
    def __init__(
        self,
        evals_dir: Path,
        embedding_client: EmbeddingClient | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.evals_dir = evals_dir
        self.embedding_client = embedding_client
        self.llm_client = llm_client

    def load_cases(self, document_id: str | None = None) -> list[EvalCase]:
        cases_dir = self.evals_dir / "cases"
        if not cases_dir.exists():
            return []

        cases = []
        for path in sorted(cases_dir.glob("*.json")):
            with open(path) as f:
                case = EvalCase(**json.load(f))
            if document_id is None or case.document_id == document_id:
                cases.append(case)
        return cases

    def evaluate(
        self,
        case: EvalCase,
        summary_result: SummarizationResult,
        source_text: str,
    ) -> EvalRunResult:
        ref_results = self._check_coverage(case.reference_points, summary_result.summary)
        covered = sum(1 for r in ref_results if r.covered)

        summary_chars = len(summary_result.summary)
        source_chars = len(source_text)
        compression = source_chars / summary_chars if summary_chars > 0 else 0.0

        return EvalRunResult(
            case_id=case.case_id,
            document_id=case.document_id,
            task=case.task,
            chunk_strategy=summary_result.chunk_strategy,
            chunk_size=summary_result.chunk_size,
            overlap=summary_result.overlap,
            model=summary_result.model,
            prompt_version=summary_result.prompt_version,
            coverage_score=covered / len(ref_results) if ref_results else 0.0,
            covered_count=covered,
            total_reference_points=len(ref_results),
            reference_results=ref_results,
            compression_ratio=round(compression, 1),
            source_chars=source_chars,
            summary_chars=summary_chars,
            input_tokens=summary_result.input_tokens,
            output_tokens=summary_result.output_tokens,
            latency_ms=summary_result.latency_ms,
            llm_calls=summary_result.llm_calls,
        )

    def _check_coverage(
        self, reference_points: list[str], summary: str
    ) -> list[ReferencePointResult]:
        if self.embedding_client and self.llm_client:
            return self._check_coverage_llm_judge(reference_points, summary)
        if self.embedding_client:
            return self._check_coverage_semantic(reference_points, summary)
        return self._check_coverage_keyword(reference_points, summary)

    def _check_coverage_llm_judge(
        self, reference_points: list[str], summary: str
    ) -> list[ReferencePointResult]:
        semantic_results = self._check_coverage_semantic(reference_points, summary)

        results = []
        for sr in semantic_results:
            verdict, reason = self._judge_single_point(sr.reference_point, summary)
            results.append(ReferencePointResult(
                reference_point=sr.reference_point,
                covered=verdict,
                matched_text=sr.matched_text,
                similarity_score=sr.similarity_score,
                llm_verdict=verdict,
                llm_reason=reason,
            ))

        return results

    def _judge_single_point(self, reference_point: str, summary: str) -> tuple[bool, str]:
        user_prompt = JUDGE_USER_PROMPT.format(
            reference_point=reference_point,
            summary=summary,
        )
        response = self.llm_client.complete(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=150,
        )
        return _parse_judge_response(response.text)

    def _check_coverage_semantic(
        self, reference_points: list[str], summary: str
    ) -> list[ReferencePointResult]:
        sentences = _split_sentences(summary)
        if not sentences:
            return [
                ReferencePointResult(reference_point=rp, covered=False)
                for rp in reference_points
            ]

        all_texts = reference_points + sentences
        embeddings = self.embedding_client.embed(all_texts)

        rp_embeddings = embeddings[: len(reference_points)]
        sent_embeddings = embeddings[len(reference_points) :]

        results = []
        for i, rp in enumerate(reference_points):
            best_score = 0.0
            best_sentence = ""
            for j, sent in enumerate(sentences):
                score = cosine_similarity(rp_embeddings[i], sent_embeddings[j])
                if score > best_score:
                    best_score = score
                    best_sentence = sent

            covered = best_score >= SIMILARITY_THRESHOLD
            results.append(ReferencePointResult(
                reference_point=rp,
                covered=covered,
                matched_text=best_sentence if covered else "",
                similarity_score=round(best_score, 4),
            ))

        return results

    def _check_coverage_keyword(
        self, reference_points: list[str], summary: str
    ) -> list[ReferencePointResult]:
        summary_lower = summary.lower()
        results = []

        for rp in reference_points:
            covered, matched = self._check_single_point_keyword(rp, summary_lower)
            results.append(ReferencePointResult(
                reference_point=rp,
                covered=covered,
                matched_text=matched,
            ))

        return results

    def _check_single_point_keyword(self, reference_point: str, summary_lower: str) -> tuple[bool, str]:
        keywords = self._extract_keywords(reference_point)
        if not keywords:
            return False, ""

        matched = [kw for kw in keywords if kw.lower() in summary_lower]
        threshold = max(1, len(keywords) // 2)

        if len(matched) >= threshold:
            return True, ", ".join(matched)
        return False, ""

    def _extract_keywords(self, text: str) -> list[str]:
        stop_words = {
            "the", "is", "a", "an", "and", "or", "of", "to", "in", "for",
            "on", "at", "by", "with", "from", "as", "are", "was", "were",
            "be", "been", "being", "has", "have", "had", "do", "does",
            "did", "will", "would", "could", "should", "may", "might",
            "that", "this", "these", "those", "it", "its", "not", "no",
        }
        words = text.replace(",", "").replace(".", "").replace("(", "").replace(")", "").split()
        return [w for w in words if w.lower() not in stop_words and len(w) > 2]


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in raw if s.strip()]


def _parse_judge_response(text: str) -> tuple[bool, str]:
    text = text.strip()
    upper = text.upper()
    if upper.startswith("YES"):
        reason = text[3:].strip().lstrip("—-–:").strip()
        return True, reason
    if upper.startswith("NO"):
        reason = text[2:].strip().lstrip("—-–:").strip()
        return False, reason
    return False, text
