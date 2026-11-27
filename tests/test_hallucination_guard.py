"""Unit tests for HallucinationGuard."""

import unittest

from src.document_parser import DocumentChunk
from src.hallucination_guard import HallucinationGuard
from src.tfidf_baseline import RetrievalResult


def _sample_result(score: float = 0.75) -> RetrievalResult:
    chunk = DocumentChunk(
        chunk_id="chunk_0",
        section="Fee Structure",
        text="The annual tuition fee for B.Tech under Category A is INR 77,800 per year.",
        metadata={},
    )
    return RetrievalResult(chunk=chunk, score=score)


class TestHallucinationGuard(unittest.TestCase):
    def test_guard_accepts_grounded_answer(self):
        guard = HallucinationGuard()
        res = [_sample_result(0.80)]
        decision = guard.verify_answer_grounding(
            "The annual tuition fee under Category A is INR 77,800.", res
        )
        self.assertTrue(decision.is_grounded)
        self.assertGreater(decision.confidence, 0.5)

    def test_guard_rejects_low_retrieval_score(self):
        guard = HallucinationGuard(min_relevance_score=0.20)
        res = [_sample_result(0.05)]
        decision = guard.check_retrieval_confidence(res)
        self.assertFalse(decision.is_grounded)

    def test_guard_rejects_ungrounded_hallucinated_answer(self):
        guard = HallucinationGuard()
        res = [_sample_result(0.80)]
        decision = guard.verify_answer_grounding(
            "Mars astronauts eat chocolate pancakes on Jupiter every Tuesday.", res
        )
        self.assertFalse(decision.is_grounded)


if __name__ == "__main__":
    unittest.main()
