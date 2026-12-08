"""Wires settings, Qdrant, encoders and the chat model into a pipeline."""

from __future__ import annotations

from app.config import Settings, load_settings
from app.embeddings import Bm25Encoder, OllamaEmbedder
from app.rag import RagPipeline, ollama_chat
from app.store import VectorStore, make_client


def build_store(s: Settings) -> VectorStore:
    return VectorStore(make_client(s.qdrant_url, s.qdrant_api_key), s.collection)


def build_pipeline(s: Settings | None = None) -> RagPipeline:
    s = s or load_settings()
    return RagPipeline(s, build_store(s), OllamaEmbedder(s.ollama_base_url, s.embed_model), Bm25Encoder(), ollama_chat(s))
