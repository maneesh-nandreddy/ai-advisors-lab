"""Dense (Qwen3-Embedding via Ollama) and sparse (BM25 via fastembed) encoders."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Protocol

import requests

QUERY_INSTRUCTION = "Given a startup or company-formation question, retrieve passages that answer it"


class DenseEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class OllamaEmbedder:
    """Qwen3-Embedding is instruction-aware: queries get a task prefix, documents do not."""

    def __init__(self, base_url: str, model: str, timeout: float = 120, cache_size: int = 256):
        self.url = f"{base_url}/api/embed"
        self.model = model
        self.timeout = timeout
        self.http = requests.Session()  # reuse the TCP connection between calls
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        r = self.http.post(self.url, json={"model": self.model, "input": inputs, "keep_alive": "30m"}, timeout=self.timeout)
        r.raise_for_status()
        return [_normalize(v) for v in r.json()["embeddings"]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 16):
            out.extend(self._embed(texts[i : i + 16]))
        return out

    def embed_query(self, text: str) -> list[float]:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        vec = self._embed([f"Instruct: {QUERY_INSTRUCTION}\nQuery: {text}"])[0]
        self._cache[text] = vec
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec


class Bm25Encoder:
    """Sparse lexical vectors. Catches exact terms (EIN, 83(b), ACRA) that dense models blur."""

    def __init__(self):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding("Qdrant/bm25")

    @staticmethod
    def _to_pair(e) -> tuple[list[int], list[float]]:
        return e.indices.tolist(), e.values.tolist()

    def encode_documents(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [self._to_pair(e) for e in self._model.embed(texts)]

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        return self._to_pair(next(iter(self._model.query_embed(text))))
