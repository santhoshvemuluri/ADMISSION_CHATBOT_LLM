# AI-Powered College Admission Chatbot (Hybrid RAG vs. TF-IDF Baseline)

A production-structured college admission chatbot comparing a **TF-IDF Lexical Baseline** against a **Hybrid RAG Pipeline** (dense semantic retrieval + BM25 lexical reranking + query expansion + hallucination guard).

## Repository Structure

```text
college-admission-chatbot/
├── app.py                          # FastAPI REST API (/chat, /benchmark, /health)
├── requirements.txt                # Project dependencies
├── .env.example                    # Optional Gemini API key configuration
├── .gitignore
├── README.md
├── data/
│   ├── admission_brochure.txt      # Structured college admission brochure
│   └── eval_dataset.json           # 12-query evaluation benchmark dataset
├── src/
│   ├── config.py                   # Paths, fusion weights, and guardrail thresholds
│   ├── document_parser.py          # Section-aware brochure parser & chunker
│   ├── tfidf_baseline.py           # Standard TF-IDF cosine similarity baseline
│   ├── hybrid_rag.py               # Dense + BM25 hybrid retriever with reranking
│   ├── hallucination_guard.py      # Retrieval confidence & answer grounding checks
│   ├── llm_generator.py            # Gemini LLM generator with offline extractive fallback
│   └── chatbot.py                  # End-to-end AdmissionChatbot orchestrator
├── evaluation/
│   └── evaluator.py                # Precision@1, Recall@3, and MRR benchmark script
└── tests/
    ├── test_document_parser.py     # Parser unit tests
    ├── test_retrievers.py          # Retriever & benchmark comparison tests
    ├── test_hallucination_guard.py # Hallucination guard unit tests
    └── test_chatbot_e2e.py         # End-to-end chatbot tests
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all unit & end-to-end tests
pytest -v

# 3. Run the TF-IDF vs. Hybrid RAG benchmark
python -m evaluation.evaluator

# 4. Launch the FastAPI server
uvicorn app:app --reload
```

## API Endpoints

- `GET /health` — Service health & indexed chunk count
- `POST /chat` — Ask an admission question (`{"query": "What is the B.Tech fee?"}`)
- `GET /benchmark` — Live Precision@1, Recall@3, and MRR comparison

## Live Demo & Endpoints

- **Live Chat UI:** [https://admission-chatbot-llm.onrender.com](https://admission-chatbot-llm.onrender.com)
- **Live Benchmark (Hybrid RAG vs. TF-IDF):** [https://admission-chatbot-llm.onrender.com/benchmark](https://admission-chatbot-llm.onrender.com/benchmark)
- **Interactive API Docs (Swagger UI):** [https://admission-chatbot-llm.onrender.com/docs](https://admission-chatbot-llm.onrender.com/docs)
- **Health Check:** [https://admission-chatbot-llm.onrender.com/health](https://admission-chatbot-llm.onrender.com/health)