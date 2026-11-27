"""TF-IDF Baseline Retriever for benchmarking against Hybrid RAG."""

from dataclasses import dataclass
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.document_parser import DocumentChunk


@dataclass
class RetrievalResult:
    """Single retrieved chunk with its similarity score."""
    chunk: DocumentChunk
    score: float


class TFIDFBaselineRetriever:
    """Standard lexical TF-IDF retriever using unigram cosine similarity."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 1))
        self.chunks: List[DocumentChunk] = []
        self.doc_matrix = None

    def fit(self, chunks: List[DocumentChunk]) -> None:
        """Fit the TF-IDF vectorizer on brochure chunks."""
        if not chunks:
            raise ValueError("Cannot fit TFIDFBaselineRetriever on empty chunks.")
        self.chunks = chunks
        corpus = [chunk.text for chunk in chunks]
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        """Return top_k chunks ranked purely by TF-IDF cosine similarity."""
        if self.doc_matrix is None:
            raise RuntimeError("Retriever must be fitted before calling retrieve().")
        if not query or not query.strip():
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievalResult(chunk=self.chunks[i], score=float(scores[i]))
            for i in top_indices
        ]
