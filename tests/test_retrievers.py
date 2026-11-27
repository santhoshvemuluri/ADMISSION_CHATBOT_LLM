"""Unit tests comparing TF-IDF Baseline and Hybrid RAG retrievers."""

import unittest

from evaluation.evaluator import run_benchmark
from src.config import BROCHURE_PATH
from src.document_parser import BrochureParser
from src.hybrid_rag import HybridRAGRetriever
from src.tfidf_baseline import TFIDFBaselineRetriever


class TestRetrievers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = BrochureParser().parse_file(BROCHURE_PATH)

    def test_tfidf_baseline_retrieves_fee_section(self):
        retriever = TFIDFBaselineRetriever()
        retriever.fit(self.chunks)

        results = retriever.retrieve("tuition fee convener quota", top_k=3)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].chunk.section, "Fee Structure")
        self.assertGreater(results[0].score, 0)

    def test_hybrid_rag_handles_synonym_query(self):
        retriever = HybridRAGRetriever(backend="lsa")
        retriever.fit(self.chunks)

        results = retriever.retrieve("What papers do I bring for verification?", top_k=3)
        self.assertEqual(results[0].chunk.section, "Required Documents")
        self.assertGreater(results[0].score, 0.2)

    def test_hybrid_rag_outperforms_or_matches_tfidf_on_benchmark(self):
        report = run_benchmark()
        tfidf = report["tfidf_baseline"]
        hybrid = report["hybrid_rag"]

        self.assertGreaterEqual(hybrid["precision_at_1"], tfidf["precision_at_1"])
        self.assertGreaterEqual(hybrid["mrr"], tfidf["mrr"])
        self.assertGreaterEqual(hybrid["precision_at_1"], 0.85)


if __name__ == "__main__":
    unittest.main()
