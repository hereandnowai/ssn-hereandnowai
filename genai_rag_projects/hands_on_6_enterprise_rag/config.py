"""
Enterprise RAG — Configuration
================================
Central configuration for the entire enterprise RAG system.
All settings are loaded from environment variables with sensible defaults.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    """Central configuration for the Enterprise RAG system."""

    # ── LLM Settings ──────────────────────────────────────────
    cerebras_api_key: str = field(default_factory=lambda: os.environ.get("CEREBRAS_API_KEY", ""))
    llm_model: str = "gpt-oss-120b"
    llm_base_url: str = "https://api.cerebras.ai/v1"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048

    # ── Embedding Settings ────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"

    # ── Chunking Settings ─────────────────────────────────────
    chunk_size: int = 500
    chunk_overlap: int = 50

    # ── Retrieval Settings ────────────────────────────────────
    top_k: int = 10          # Number of chunks to retrieve
    rerank_top_k: int = 5    # Number of chunks after reranking
    bm25_weight: float = 0.3  # Weight for BM25 in hybrid search
    dense_weight: float = 0.7 # Weight for dense (embedding) search

    # ── Vector DB Settings ────────────────────────────────────
    vector_db_type: str = "faiss"  # "faiss" or "chroma"
    vector_db_path: str = "./data/vector_db"
    chroma_collection: str = "enterprise_rag"

    # ── Cache Settings ────────────────────────────────────────
    cache_enabled: bool = True
    cache_ttl: int = 3600  # seconds
    cache_max_size: int = 1000

    # ── Logging & Observability ───────────────────────────────
    log_level: str = "INFO"
    enable_tracing: bool = False

    # ── Server Settings ───────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    ui_port: int = 7865

    @classmethod
    def from_env(cls) -> "Config":
        """Create config from environment variables with defaults."""
        return cls(
            cerebras_api_key=os.environ.get("CEREBRAS_API_KEY", ""),
            llm_temperature=float(os.environ.get("LLM_TEMPERATURE", "0.7")),
            chunk_size=int(os.environ.get("CHUNK_SIZE", "500")),
            top_k=int(os.environ.get("TOP_K", "10")),
            rerank_top_k=int(os.environ.get("RERANK_TOP_K", "5")),
            vector_db_type=os.environ.get("VECTOR_DB_TYPE", "faiss"),
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
        )


# Singleton config instance
config = Config.from_env()
