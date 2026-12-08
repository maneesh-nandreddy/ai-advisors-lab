"""Runtime settings for the RAG pipeline, read from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    qdrant_url: str
    qdrant_api_key: str | None
    collection: str
    ollama_base_url: str
    embed_model: str
    chat_model: str
    top_k: int
    min_dense_score: float
    max_context_chars: int
    chat_num_ctx: int
    chat_max_tokens: int
    request_timeout: float

    @property
    def redacted(self) -> dict:
        """Safe-to-print view: never exposes the API key."""
        d = dict(self.__dict__)
        d["qdrant_api_key"] = "set" if self.qdrant_api_key else "unset"
        d["qdrant_url"] = "cloud" if "cloud.qdrant.io" in self.qdrant_url else self.qdrant_url
        return d


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    env = os.environ.get
    return Settings(
        qdrant_url=env("QDRANT_URL", "http://localhost:6333"),
        qdrant_api_key=env("QDRANT_API_KEY") or None,
        collection=env("QDRANT_COLLECTION", "advisors_synthetic_v1"),
        ollama_base_url=env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        embed_model=env("EMBED_MODEL", "qwen3-embedding:0.6b"),
        chat_model=env("CHAT_MODEL", "qwen3:1.7b"),
        top_k=int(env("RAG_TOP_K", "4")),
        # Cosine floor on the dense score; below it we refuse instead of guessing.
        min_dense_score=float(env("RAG_MIN_DENSE_SCORE", "0.45")),
        max_context_chars=int(env("RAG_MAX_CONTEXT_CHARS", "6000")),
        chat_num_ctx=int(env("CHAT_NUM_CTX", "4096")),
        chat_max_tokens=int(env("CHAT_MAX_TOKENS", "400")),
        request_timeout=float(env("RAG_REQUEST_TIMEOUT", "180")),
    )
