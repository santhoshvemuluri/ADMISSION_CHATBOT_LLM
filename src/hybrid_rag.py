"""Hybrid RAG Retriever combining dense semantic retrieval and lexical reranking."""
from src.hallucination_guard import STOPWORDS
from collections import Counter
import math
import re
from typing import Dict, List, Optional
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.config import DENSE_WEIGHT, EMBEDDING_BACKEND, LEXICAL_WEIGHT
from src.document_parser import DocumentChunk
from src.tfidf_baseline import RetrievalResult


# Domain synonym expansion to bridge student phrasing with brochure terminology
SYNONYM_MAP: Dict[str, List[str]] = {
    "cost": ["fee", "tuition", "charges", "annual"],
    "salary": ["package", "lpa", "placements", "recruiters"],
    "papers": ["documents", "certificates", "memo", "verification"],
    "bus": ["buses", "transport", "transportation", "campus"],
    "phone": ["call", "contact", "helpdesk"],
    "exams": ["eapcet", "eamcet", "jee", "ecet", "entrance"],
    "branches": ["programs", "cse", "aiml", "data", "science", "engineering"],
    "diploma": ["lateral", "entry", "ecet", "second"],
    "start": ["commence", "dates", "classes", "august"],
    "scholarship": ["scholarships", "reimbursement", "jvd", "merit", "aid"],
    # Cutoffs & Ranks
    "rank": ["cutoff", "closing", "eapcet", "seat"],
    "ranks": ["cutoff", "closing", "eapcet", "seat"],
    "cut": ["cutoff", "rank", "closing"],
    "cutoff": ["rank", "closing", "eapcet", "category"],
    "cutoffs": ["rank", "closing", "eapcet", "category"],
    "closing": ["cutoff", "rank", "eapcet"],
    "oc": ["general", "cutoff", "rank"],
    "ews": ["cutoff", "rank", "category"],
    "bc": ["cutoff", "rank", "category"],

    # Scholarships & Fee Reimbursement
    "scholarship": ["reimbursement", "jnanabhumi", "aicte", "nsp", "rtf"],
    "scholarships": ["reimbursement", "jnanabhumi", "aicte", "nsp", "rtf"],
    "reimbursement": ["scholarship", "jnanabhumi", "rtf", "convener"],
    "jnanabhumi": ["scholarship", "reimbursement", "rtf", "ap"],
    "rtf": ["reimbursement", "scholarship", "jnanabhumi"],
    "nsp": ["scholarship", "aicte", "national"],
}


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def _expand_query(query: str) -> str:
    tokens = _tokenize(query)
    expanded = list(tokens)
    for token in tokens:
        if token in SYNONYM_MAP:
            expanded.extend(SYNONYM_MAP[token])
    return " ".join(expanded)


class BM25Scorer:
    """Lightweight Okapi BM25 lexical scorer for reranking."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: Dict[str, int] = {}
        self.doc_lens: List[int] = []
        self.avg_dl: float = 0.0
        self.term_freqs: List[Counter] = []
        self.num_docs: int = 0

    def fit(self, documents: List[str]) -> None:
        self.num_docs = len(documents)
        self.term_freqs = []
        self.doc_lens = []
        self.doc_freqs = {}

        for doc in documents:
            tokens = _tokenize(doc)
            self.doc_lens.append(len(tokens))
            counts = Counter(tokens)
            self.term_freqs.append(counts)
            for term in counts:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1

        self.avg_dl = sum(self.doc_lens) / max(self.num_docs, 1)

    def score_all(self, query: str) -> np.ndarray:
        tokens = _tokenize(query)
        scores = np.zeros(self.num_docs, dtype=float)

        for idx in range(self.num_docs):
            dl = self.doc_lens[idx]
            tf_map = self.term_freqs[idx]
            score = 0.0
            for term in tokens:
                if term not in tf_map:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1 + (self.num_docs - df + 0.5) / (df + 0.5))
                tf = tf_map[term]
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / max(self.avg_dl, 1e-6)))
                score += idf * ((tf * (self.k1 + 1)) / max(denom, 1e-6))
            scores[idx] = score
        return scores


class HybridRAGRetriever:
    """
    Hybrid Retrieval Pipeline:
    1. Semantic Dense Retrieval (Sentence-Transformers if available, else LSA/SVD dense vectors)
    2. Lexical Reranking (BM25 + section-title boosted n-gram matching with query expansion)
    3. Weighted Score Fusion
    """

    def __init__(
        self,
        dense_weight: float = DENSE_WEIGHT,
        lexical_weight: float = LEXICAL_WEIGHT,
        backend: str = EMBEDDING_BACKEND,
    ) -> None:
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight
        self.backend = backend
        self.chunks: List[DocumentChunk] = []

        self._st_model = None
        self._dense_embeddings: Optional[np.ndarray] = None
        self._char_word_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._svd: Optional[TruncatedSVD] = None
        self._bm25 = BM25Scorer()

    def _try_load_sentence_transformer(self) -> None:
        if self.backend == "lsa":
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            self._st_model = None

    def fit(self, chunks: List[DocumentChunk]) -> None:
        """Index brochure chunks for both dense and lexical retrieval."""
        if not chunks:
            raise ValueError("Cannot fit HybridRAGRetriever on empty chunks.")
        self.chunks = chunks

        # Include section titles in indexed text to strengthen topical alignment
        enriched_docs = [f"{c.section}. {c.text}" for c in chunks]
        self._bm25.fit(enriched_docs)

        self._try_load_sentence_transformer()
        if self._st_model is not None:
            raw_emb = self._st_model.encode(enriched_docs, convert_to_numpy=True)
            self._dense_embeddings = normalize(raw_emb)
        else:
            tfidf_mat = self._char_word_vectorizer.fit_transform(enriched_docs)
            n_components = min(max(2, len(chunks) - 1), tfidf_mat.shape[1] - 1, 64)
            if n_components >= 2:
                self._svd = TruncatedSVD(n_components=n_components, random_state=42)
                dense = self._svd.fit_transform(tfidf_mat)
                self._dense_embeddings = normalize(dense)
            else:
                self._svd = None
                self._dense_embeddings = normalize(tfidf_mat.toarray())

    def _dense_scores(self, expanded_query: str) -> np.ndarray:
        assert self._dense_embeddings is not None
        if self._st_model is not None:
            q_vec = self._st_model.encode([expanded_query], convert_to_numpy=True)
            q_vec = normalize(q_vec)
        else:
            q_tfidf = self._char_word_vectorizer.transform([expanded_query])
            if self._svd is not None:
                q_vec = normalize(self._svd.transform(q_tfidf))
            else:
                q_vec = normalize(q_tfidf.toarray())

        scores = cosine_similarity(q_vec, self._dense_embeddings).flatten()
        return np.clip(scores, 0.0, 1.0)

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        max_val = float(np.max(scores)) if len(scores) else 0.0
        if max_val <= 1e-9:
            return np.zeros_like(scores)
        return scores / max_val

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        """Retrieve and rerank chunks using hybrid dense + lexical fusion."""
        if not self.chunks:
            raise RuntimeError("Retriever must be fitted before calling retrieve().")
        if not query or not query.strip():
            return []

        expanded_query = _expand_query(query)
        dense_raw = self._dense_scores(expanded_query)
        bm25_raw = self._bm25.score_all(expanded_query)

        # Normalize lexical scores only when there is a positive lexical signal
        bm25_norm = self._normalize_scores(bm25_raw)
        dense_norm = self._normalize_scores(dense_raw) if float(np.max(dense_raw)) > 0.1 else dense_raw

        # Preserve absolute confidence magnitude so out-of-domain queries stay low
        confidence_scale = max(float(np.max(dense_raw)), min(1.0, float(np.max(bm25_raw)) / 5.0))
        fused_scores = (
            self.dense_weight * dense_norm + self.lexical_weight * bm25_norm
        ) * confidence_scale

        top_indices = np.argsort(fused_scores)[::-1][:top_k]
        return [
            RetrievalResult(chunk=self.chunks[i], score=float(fused_scores[i]))
            for i in top_indices
        ]
