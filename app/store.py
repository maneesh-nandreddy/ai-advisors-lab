"""Qdrant vector store: one collection, dense + BM25 sparse vectors, payload-filtered hybrid search."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from qdrant_client import QdrantClient, models

from app.docs import Chunk

DENSE = "dense"
SPARSE = "bm25"
GENERAL = "GENERAL"  # jurisdiction-neutral guidance that applies anywhere


@dataclass(frozen=True)
class Hit:
    doc_id: str
    title: str
    jurisdiction: str
    topic: str
    text: str
    synthetic: bool
    reviewed: bool
    rrf_score: float  # rank-fusion score: good for ordering, meaningless as an absolute
    dense_score: float  # cosine similarity: used for the refuse-below-threshold gate


def make_client(url: str, api_key: str | None, timeout: int = 60) -> QdrantClient:
    # httpx closes idle connections after 5s. Between questions the LLM takes longer than that, so every search
    # paid a fresh TLS handshake to the cloud region (~+0.7-1.1s measured). Keep the connection open instead.
    limits = httpx.Limits(max_keepalive_connections=10, keepalive_expiry=300)
    return QdrantClient(url=url, api_key=api_key, timeout=timeout, limits=limits)


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    def ensure_collection(self, dim: int, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if exists:
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field in ("jurisdiction", "topic", "doc_id"):
            self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[tuple[list[int], list[float]]]) -> None:
        assert len(chunks) == len(dense) == len(sparse)
        points = [
            models.PointStruct(
                id=c.point_id,
                vector={DENSE: d, SPARSE: models.SparseVector(indices=s[0], values=s[1])},
                payload={
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "jurisdiction": c.jurisdiction,
                    "topic": c.topic,
                    "chunk_index": c.index,
                    "text": c.text,
                    "synthetic": c.synthetic,
                    "reviewed": c.reviewed,
                },
            )
            for c, d, s in zip(chunks, dense, sparse)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def count(self, jurisdictions: list[str] | None = None) -> int:
        flt = _jurisdiction_filter(jurisdictions)
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def search(
        self,
        dense: list[float],
        sparse: tuple[list[int], list[float]],
        jurisdictions: list[str] | None,
        limit: int,
        candidates: int = 20,
    ) -> list[Hit]:
        flt = _jurisdiction_filter(jurisdictions)
        res = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, limit=candidates, filter=flt),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse[0], values=sparse[1]),
                    using=SPARSE,
                    limit=candidates,
                    filter=flt,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=[DENSE],
        )
        hits = []
        for p in res.points:
            vec = p.vector[DENSE] if isinstance(p.vector, dict) else p.vector
            cos = sum(a * b for a, b in zip(dense, vec))  # both unit-length
            pl = p.payload
            hits.append(
                Hit(
                    doc_id=pl["doc_id"],
                    title=pl["title"],
                    jurisdiction=pl["jurisdiction"],
                    topic=pl["topic"],
                    text=pl["text"],
                    synthetic=pl.get("synthetic", True),
                    reviewed=pl.get("reviewed", False),
                    rrf_score=p.score,
                    dense_score=cos,
                )
            )
        return hits


def _jurisdiction_filter(jurisdictions: list[str] | None) -> models.Filter | None:
    if not jurisdictions:
        return None
    return models.Filter(must=[models.FieldCondition(key="jurisdiction", match=models.MatchAny(any=jurisdictions))])
