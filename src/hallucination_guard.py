"""Hallucination guard to verify retrieval relevance and answer faithfulness."""

from dataclasses import dataclass
import re
from typing import List, Set

from src.config import MIN_GROUNDING_OVERLAP, MIN_RELEVANCE_SCORE
from src.tfidf_baseline import RetrievalResult

STOPWORDS: Set[str] = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "in", "on", "of",
    "to", "for", "with", "at", "by", "from", "as", "be", "this", "that", "it",
    "can", "will", "be", "have", "has", "had", "do", "does", "you", "your",
}


@dataclass
class GuardDecision:
    """Result of hallucination guard verification."""
    is_grounded: bool
    confidence: float
    reason: str


class HallucinationGuard:
    """Checks both retrieval confidence and lexical grounding of generated answers."""

    def __init__(
        self,
        min_relevance_score: float = MIN_RELEVANCE_SCORE,
        min_grounding_overlap: float = MIN_GROUNDING_OVERLAP,
    ) -> None:
        self.min_relevance_score = min_relevance_score
        self.min_grounding_overlap = min_grounding_overlap

    @staticmethod
    def _content_tokens(text: str) -> Set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}

    def check_retrieval_confidence(self, results: List[RetrievalResult]) -> GuardDecision:
        """Reject queries when retrieved context does not meet minimum similarity."""
        if not results:
            return GuardDecision(
                is_grounded=False,
                confidence=0.0,
                reason="No relevant brochure sections were retrieved.",
            )

        top_score = results[0].score
        if top_score < self.min_relevance_score:
            return GuardDecision(
                is_grounded=False,
                confidence=top_score,
                reason=f"Top retrieval score ({top_score:.3f}) below threshold ({self.min_relevance_score}).",
            )

        return GuardDecision(
            is_grounded=True,
            confidence=top_score,
            reason="Retrieval confidence passed.",
        )

    def verify_answer_grounding(
        self, answer: str, results: List[RetrievalResult]
    ) -> GuardDecision:
        """Verify that key content tokens in the answer appear in retrieved context."""
        retrieval_check = self.check_retrieval_confidence(results)
        if not retrieval_check.is_grounded:
            return retrieval_check

        answer_tokens = self._content_tokens(answer)
        if not answer_tokens:
            return GuardDecision(
                is_grounded=False,
                confidence=0.0,
                reason="Generated answer contains no verifiable content.",
            )

        context_text = " ".join(f"{r.chunk.section} {r.chunk.text}" for r in results)
        context_tokens = self._content_tokens(context_text)

        overlap_ratio = len(answer_tokens & context_tokens) / len(answer_tokens)
        if overlap_ratio < self.min_grounding_overlap:
            return GuardDecision(
                is_grounded=False,
                confidence=overlap_ratio,
                reason=f"Answer grounding overlap ({overlap_ratio:.2f}) below threshold ({self.min_grounding_overlap}).",
            )

        return GuardDecision(
            is_grounded=True,
            confidence=round(min(1.0, (retrieval_check.confidence + overlap_ratio) / 2), 4),
            reason="Answer is grounded in verified brochure context.",
        )
