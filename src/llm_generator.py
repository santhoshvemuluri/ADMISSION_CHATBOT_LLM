"""Grounded response generator with optional Gemini API integration."""

import re
from typing import List

from src.config import GEMINI_API_KEY
from src.tfidf_baseline import RetrievalResult


class GroundedGenerator:
    """
    Generates concise answers strictly from retrieved brochure chunks.
    Uses Gemini API when GEMINI_API_KEY is configured; otherwise uses a
    deterministic sentence-level extractive fallback for 100% offline reliability.
    """

    def __init__(self, api_key: str = GEMINI_API_KEY) -> None:
        self.api_key = api_key

    def generate(self, query: str, results: List[RetrievalResult]) -> str:
        """Generate an answer grounded strictly in retrieved context."""
        if not results:
            return (
                "I could not find information related to your query in the official "
                "admission brochure. Please contact admissions@college.edu.in for help."
            )

        if self.api_key:
            llm_response = self._generate_with_gemini(query, results)
            if llm_response:
                return llm_response

        return self._extractive_fallback(query, results)

    def _generate_with_gemini(
        self, query: str, results: List[RetrievalResult]
    ) -> str:
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=self.api_key)
            context_block = "\n\n".join(
                f"[{r.chunk.section}] {r.chunk.text}" for r in results
            )
            prompt = (
                "You are a helpful college admission assistant. Answer the student's "
                "question using ONLY the provided brochure context. Do not invent facts.\n\n"
                f"Context:\n{context_block}\n\n"
                f"Question: {query}\nAnswer:"
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return (response.text or "").strip()
        except Exception:
            return ""

    @staticmethod
    def _extractive_fallback(query: str, results: List[RetrievalResult]) -> str:
        """Select the most relevant sentences from the top retrieved section."""
        top_chunk = results[0].chunk
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", top_chunk.text)
            if s.strip()
        ]
        if len(sentences) <= 2:
            return f"According to {top_chunk.section}: {top_chunk.text}"

        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for idx, sent in enumerate(sentences):
            sent_terms = set(re.findall(r"[a-z0-9]+", sent.lower()))
            overlap = len(query_terms & sent_terms)
            scored.append((overlap, -idx, sent))

        scored.sort(reverse=True)
        selected = [s for _, _, s in scored[:2]]
        return f"According to {top_chunk.section}: " + " ".join(selected)
