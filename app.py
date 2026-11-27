"""FastAPI web service exposing the College Admission Chatbot."""

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from evaluation.evaluator import run_benchmark
from src.chatbot import AdmissionChatbot

app = FastAPI(
    title="AI College Admission Chatbot",
    description="Hybrid RAG Admission Chatbot with Hallucination Guard & TF-IDF Benchmark",
    version="1.0.0",
)

chatbot = AdmissionChatbot(use_hybrid=True)


@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Student admission question")
    top_k: int = Field(default=3, ge=1, le=5)


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: float
    is_grounded: bool
    retriever_used: str


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "chunks_indexed": len(chatbot.chunks)}


@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(payload: QueryRequest) -> QueryResponse:
    res = chatbot.ask(payload.query, top_k=payload.top_k)
    return QueryResponse(
        answer=res.answer,
        sources=res.sources,
        confidence=res.confidence,
        is_grounded=res.is_grounded,
        retriever_used=res.retriever_used,
    )


@app.get("/benchmark")
def benchmark_endpoint() -> dict:
    return run_benchmark()