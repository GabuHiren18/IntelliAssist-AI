"""
Central configuration for IntelliAssist AI.
Reads settings from environment variables (.env file) with sensible defaults
so the project runs locally even without any API key.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- LLM backend selection -------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
LLM_BACKEND = os.getenv("LLM_BACKEND", "local").strip().lower()  # openai | gemini | local

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
LOCAL_GENERATION_MODEL = os.getenv("LOCAL_GENERATION_MODEL", "google/flan-t5-base")

# ---- Embeddings / vector store ---------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vector_store")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "4"))

# ---- Summarisation / sentiment models ---------------------------------------
SUMMARIZATION_MODEL = os.getenv("SUMMARIZATION_MODEL", "sshleifer/distilbart-cnn-12-6")
SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english")

# ---- Misc --------------------------------------------------------------------
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join("data", "uploaded"))
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".docx")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)


def resolve_backend() -> str:
    """Decide which LLM backend to actually use, respecting LLM_BACKEND
    but falling back gracefully if the preferred key is missing."""
    if LLM_BACKEND == "openai" and OPENAI_API_KEY:
        return "openai"
    if LLM_BACKEND == "gemini" and GEMINI_API_KEY:
        return "gemini"
    if LLM_BACKEND == "local":
        return "local"
    # LLM_BACKEND was invalid or the preferred key is missing -> auto-detect
    if OPENAI_API_KEY:
        return "openai"
    if GEMINI_API_KEY:
        return "gemini"
    return "local"
