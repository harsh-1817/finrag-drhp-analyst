"""Centralized configuration loaded from environment variables and defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _detect_repo_root() -> Path:
    """Resolve repository root relative to this module."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    pdf_path: Path
    chunks_path: Path
    vector_db_dir: Path
    collection_name: str
    ollama_base_url: str
    embed_model: str
    llm_model: str
    chunk_size: int
    chunk_overlap: int
    cross_page_overlap: int
    cover_table_pages: int
    embed_batch_size: int
    top_k: int
    candidate_k: int
    rrf_k: int
    min_cosine_similarity: float
    embed_timeout: int
    llm_timeout: int
    temperature: float


def load_settings() -> Settings:
    """Build immutable runtime settings from environment variables."""
    root = _detect_repo_root()

    def _path(env_key: str, default_rel: str) -> Path:
        raw = os.getenv(env_key, default_rel)
        p = Path(raw)
        return p if p.is_absolute() else (root / p)

    return Settings(
        repo_root=root,
        pdf_path=_path("FINRAG_PDF_PATH", "sample.pdf"),
        chunks_path=_path("FINRAG_CHUNKS_PATH", "chunks_v2.json"),
        vector_db_dir=_path("FINRAG_VECTOR_DB_DIR", "vector_db_v2"),
        collection_name=os.getenv("FINRAG_COLLECTION", "finrag_v2"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        embed_model=os.getenv("FINRAG_EMBED_MODEL", "nomic-embed-text"),
        llm_model=os.getenv("FINRAG_LLM_MODEL", "qwen2.5:3b"),
        chunk_size=int(os.getenv("FINRAG_CHUNK_SIZE", "1200")),
        chunk_overlap=int(os.getenv("FINRAG_CHUNK_OVERLAP", "200")),
        cross_page_overlap=int(os.getenv("FINRAG_CROSS_PAGE_OVERLAP", "320")),
        cover_table_pages=int(os.getenv("FINRAG_COVER_TABLE_PAGES", "0")),
        embed_batch_size=int(os.getenv("FINRAG_EMBED_BATCH_SIZE", "16")),
        top_k=int(os.getenv("FINRAG_TOP_K", "6")),
        candidate_k=int(os.getenv("FINRAG_CANDIDATE_K", "25")),
        rrf_k=int(os.getenv("FINRAG_RRF_K", "60")),
        min_cosine_similarity=float(os.getenv("FINRAG_MIN_COSINE", "0.45")),
        embed_timeout=int(os.getenv("FINRAG_EMBED_TIMEOUT", "120")),
        llm_timeout=int(os.getenv("FINRAG_LLM_TIMEOUT", "180")),
        temperature=float(os.getenv("FINRAG_TEMPERATURE", "0.0")),
    )
