"""Configuration settings for the College Admission Chatbot."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
BROCHURE_PATH = DATA_DIR / "admission_brochure.txt"
EVAL_DATASET_PATH = DATA_DIR / "eval_dataset.json"

# Retrieval & Hybrid Fusion Hyperparameters
TOP_K_RETRIEVAL = 3
DENSE_WEIGHT = 0.55
LEXICAL_WEIGHT = 0.45

# Hallucination Guard Thresholds
MIN_RELEVANCE_SCORE = 0.12
MIN_GROUNDING_OVERLAP = 0.25

# Optional API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
