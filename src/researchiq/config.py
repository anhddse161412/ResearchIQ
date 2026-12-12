from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def env_path(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@dataclass(frozen=True)
class Settings:
    # LLM runtime & fallback
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    llm_fallback_providers: str = os.getenv("LLM_FALLBACK_PROVIDERS", "")
    ollama_base_url: str = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    )
    ollama_model: str = os.getenv("OLLAMA_MODEL", "")
    ollama_timeout_seconds: int = int(
        os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")
    )
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "4096"))

    # External API providers (optional fallback)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv(
        "OPENAI_BASE_URL", "https://api.openai.com/v1"
    )
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Backend API URL (for Streamlit frontend)
    api_base_url: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

    # RAG
    rag_max_context_chars: int = int(
        os.getenv("RAG_MAX_CONTEXT_CHARS", "6000")
    )

    # Data
    chunks_path: Path = env_path(
        "DATA_CHUNKS_PATH", "data/processed/chunks.jsonl"
    )
    embeddings_path: Path = env_path(
        "DATA_EMBEDDINGS_PATH", "data/processed/embeddings.npy"
    )

    # Retrieval models
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
    )
    reranker_model_name: str = os.getenv(
        "RERANKER_MODEL_NAME",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    )


settings = Settings()
