"""Benchmark evaluation comparing TF-IDF Baseline against Hybrid RAG."""

import json
from pathlib import Path
from typing import Dict, List

from src.config import BROCHURE_PATH, EVAL_DATASET_PATH
from src.document_parser import BrochureParser
from src.hybrid_rag import HybridRAGRetriever
from src.tfidf_baseline import TFIDFBaselineRetriever


def evaluate_retriever(retriever, eval_items: List[dict], top_k: int = 3) -> Dict[str, float]:
    """Compute Precision@1, Recall@K, and Mean Reciprocal Rank (MRR)."""
    total = len(eval_items)
    if total == 0:
        return {"precision_at_1": 0.0, "recall_at_k": 0.0, "mrr": 0.0}

    p1_hits = 0
    recall_hits = 0
    reciprocal_ranks: List[float] = []

    for item in eval_items:
        query = item["query"]
        expected = item["expected_section"]
        results = retriever.retrieve(query, top_k=top_k)
        sections = [r.chunk.section for r in results]

        if sections and sections[0] == expected:
            p1_hits += 1

        if expected in sections:
            recall_hits += 1
            rank = sections.index(expected) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    return {
        "precision_at_1": round(p1_hits / total, 4),
        "recall_at_k": round(recall_hits / total, 4),
        "mrr": round(sum(reciprocal_ranks) / total, 4),
    }


def run_benchmark(
    brochure_path: Path = BROCHURE_PATH,
    eval_path: Path = EVAL_DATASET_PATH,
    top_k: int = 3,
) -> Dict[str, Dict[str, float]]:
    """Run side-by-side evaluation of TF-IDF Baseline and Hybrid RAG."""
    parser = BrochureParser()
    chunks = parser.parse_file(brochure_path)
    eval_items = json.loads(Path(eval_path).read_text(encoding="utf-8"))

    tfidf = TFIDFBaselineRetriever()
    tfidf.fit(chunks)

    hybrid = HybridRAGRetriever(backend="lsa")
    hybrid.fit(chunks)

    tfidf_metrics = evaluate_retriever(tfidf, eval_items, top_k=top_k)
    hybrid_metrics = evaluate_retriever(hybrid, eval_items, top_k=top_k)

    return {
        "tfidf_baseline": tfidf_metrics,
        "hybrid_rag": hybrid_metrics,
        "improvement": {
            "precision_at_1_delta": round(
                hybrid_metrics["precision_at_1"] - tfidf_metrics["precision_at_1"], 4
            ),
            "recall_at_k_delta": round(
                hybrid_metrics["recall_at_k"] - tfidf_metrics["recall_at_k"], 4
            ),
            "mrr_delta": round(hybrid_metrics["mrr"] - tfidf_metrics["mrr"], 4),
        },
    }


if __name__ == "__main__":
    report = run_benchmark()
    print("=== Admission Chatbot Retrieval Benchmark ===")
    print(json.dumps(report, indent=2))
