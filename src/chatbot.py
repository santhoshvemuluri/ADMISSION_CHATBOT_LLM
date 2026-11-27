"""End-to-end Admission Chatbot orchestrating parsing, retrieval, generation, and guardrails."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.config import BROCHURE_PATH, TOP_K_RETRIEVAL
from src.document_parser import BrochureParser, DocumentChunk
from src.hallucination_guard import GuardDecision, HallucinationGuard
from src.hybrid_rag import HybridRAGRetriever
from src.llm_generator import GroundedGenerator
from src.tfidf_baseline import RetrievalResult, TFIDFBaselineRetriever


@dataclass
class ChatResponse:
    """Structured response returned by the admission chatbot."""
    answer: str
    sources: List[str]
    confidence: float
    is_grounded: bool
    retriever_used: str


class AdmissionChatbot:
    """Main chatbot facade supporting Hybrid RAG (default) or TF-IDF baseline."""

    FALLBACK_MESSAGE = (
    "I do not have verified information about that in the Pragati Engineering College "
    "admission brochure. Please contact the Admission Office at pragati@pragati.ac.in or +91 7330826667."
    )
    def __init__(
        self,
        brochure_path: Path = BROCHURE_PATH,
        use_hybrid: bool = True,
        embedding_backend: str = "lsa",
    ) -> None:
        self.parser = BrochureParser()
        self.chunks: List[DocumentChunk] = self.parser.parse_file(brochure_path)
        self.use_hybrid = use_hybrid

        if use_hybrid:
            self.retriever = HybridRAGRetriever(backend=embedding_backend)
        else:
            self.retriever = TFIDFBaselineRetriever()

        self.retriever.fit(self.chunks)
        self.guard = HallucinationGuard()
        self.generator = GroundedGenerator()

    def ask(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> ChatResponse:
        """Process a student query and return a verified, grounded response."""
        retriever_name = "HybridRAG" if self.use_hybrid else "TFIDFBaseline"
        if not query or not query.strip():
            return ChatResponse(
                answer="Please enter a valid admission-related question.",
                sources=[],
                confidence=0.0,
                is_grounded=False,
                retriever_used=retriever_name,
            )

        results: List[RetrievalResult] = self.retriever.retrieve(query, top_k=top_k)
        retrieval_decision: GuardDecision = self.guard.check_retrieval_confidence(results)

        if not retrieval_decision.is_grounded:
            return ChatResponse(
                answer=self.FALLBACK_MESSAGE,
                sources=[],
                confidence=round(retrieval_decision.confidence, 4),
                is_grounded=False,
                retriever_used=retriever_name,
            )

        draft_answer = self.generator.generate(query, results)
        grounding_decision = self.guard.verify_answer_grounding(draft_answer, results)

        if not grounding_decision.is_grounded:
            return ChatResponse(
                answer=self.FALLBACK_MESSAGE,
                sources=[],
                confidence=round(grounding_decision.confidence, 4),
                is_grounded=False,
                retriever_used=retriever_name,
            )

        sources = [r.chunk.section for r in results if r.score > 0]
        return ChatResponse(
            answer=draft_answer,
            sources=sources,
            confidence=round(grounding_decision.confidence, 4),
            is_grounded=True,
            retriever_used=retriever_name,
        )
