"""Embed and upsert the reference documents into Qdrant.

    python -m scripts.ingest [--dir data/synthetic] [--recreate]
Re-running is safe: point IDs are deterministic, so chunks are upserted, not duplicated.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from app.config import ROOT, load_settings
from app.docs import chunk_document, load_documents
from app.embeddings import Bm25Encoder, OllamaEmbedder
from app.factory import build_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection first")
    a = ap.parse_args()

    s = load_settings()
    docs = load_documents(Path(a.dir))
    chunks = [c for d in docs for c in chunk_document(d)]
    print(f"{len(docs)} documents -> {len(chunks)} chunks | collection={s.collection} | embed={s.embed_model}")

    t = time.perf_counter()
    embedder, sparse = OllamaEmbedder(s.ollama_base_url, s.embed_model), Bm25Encoder()
    dense = embedder.embed_documents([c.text for c in chunks])
    sp = sparse.encode_documents([c.text for c in chunks])
    print(f"embedded in {time.perf_counter() - t:.1f}s (dim={len(dense[0])})")

    store = build_store(s)
    store.ensure_collection(dim=len(dense[0]), recreate=a.recreate)
    t = time.perf_counter()
    store.upsert(chunks, dense, sp)
    print(f"upserted in {time.perf_counter() - t:.1f}s -> {store.count()} points in collection")


if __name__ == "__main__":
    main()
