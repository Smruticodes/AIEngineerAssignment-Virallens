from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Paths
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    vector_index_dir: Path = Path("artifacts") / "rag_index"

    # RAG
    chunk_size: int = 1200
    chunk_overlap: int = 200
    retriever_k: int = 6

    # Models
    groq_model: str = "llama-3.1-8b-instant"
    baseline_embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Q2
    domain_embedder_vector_size: int = 200
    domain_embedder_window: int = 5
    domain_embedder_min_count: int = 2


def get_settings() -> Settings:
    # Ensure secrets in `.env` are available to libraries reading from os.environ.
    # (BaseSettings reads `.env` for *its own* fields, but does not export vars.)
    # We explicitly override existing env vars so `.env` is the single source of truth
    # (otherwise an earlier `export GROQ_API_KEY=...` in the same shell will win).
    load_dotenv(override=True)
    return Settings()

