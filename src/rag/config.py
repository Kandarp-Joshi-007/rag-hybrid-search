"""Central configuration.

Every knob lives here and is read from environment variables (or a `.env` file),
so the same code runs locally, in Docker and in CI without edits.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
VerifierKind = Literal["nli", "llm", "none"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # --- Corpus / ingestion -------------------------------------------------
    corpus_dir: Path = Path("data/corpus")
    chunker: Literal["markdown", "fixed"] = "markdown"
    chunk_max_words: int = Field(220, ge=32, le=2000)
    chunk_overlap_words: int = Field(40, ge=0, le=500)
    # Optional YAML mapping of doc_id globs to groups, e.g. {"people/*": ["people-ops"]}
    acl_rules_file: Path | None = None
    url_prefix: str | None = "https://posthog.com/handbook"

    # --- Vector store -------------------------------------------------------
    # "local:<path>" or ":memory:" runs Qdrant embedded in-process (great for tests/CI);
    # an http(s) URL talks to a Qdrant server (Docker Compose / production).
    qdrant_location: str = "local:.qdrant"
    qdrant_api_key: str | None = None
    collection: str = "handbook"

    # --- Models ---------------------------------------------------------------
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "Xenova/nli-deberta-v3-xsmall"
    nli_revision: str | None = None  # pin to a commit SHA for reproducible deployments
    model_cache_dir: Path | None = None

    # --- Retrieval ------------------------------------------------------------
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    candidate_k: int = Field(30, ge=1, le=200)  # per-retriever candidates fed to RRF/reranker
    top_k: int = Field(6, ge=1, le=50)  # chunks passed to the LLM
    # Below this reranker score (a logit) we refuse before calling the LLM.
    min_rerank_score: float = -4.0

    # --- Generation -----------------------------------------------------------
    # Which LLM backend to use. See rag.llm.registry for the full list.
    llm_provider: str = "ollama"
    llm_model: str | None = None  # None = provider default
    llm_base_url: str | None = None  # for ollama / openai_compatible
    llm_temperature: float = 0.0
    llm_max_tokens: int = 700
    llm_timeout_s: float = 120.0

    # --- Citation verification ---------------------------------------------------
    verifier: VerifierKind = "nli"
    # The NLI model reads each source in windows of 1..N sentences; 0 = whole passage.
    nli_window_sentences: int = Field(3, ge=0, le=10)
    support_threshold: float = Field(0.7, ge=0.0, le=1.0)
    # Refuse if fewer than this fraction of cited sentences are supported.
    min_supported_fraction: float = Field(0.5, ge=0.0, le=1.0)

    # --- API / ops ----------------------------------------------------------------
    cors_origins: list[str] = ["http://localhost:3000"]
    cache_ttl_s: int = 300
    cache_max_items: int = 512
    api_key: str | None = None  # if set, requests must send X-API-Key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
