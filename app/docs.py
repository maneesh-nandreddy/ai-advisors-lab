"""Load reference documents (markdown + simple frontmatter) and chunk them."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

_NAMESPACE = uuid.UUID("6f1c1d1e-0a55-4c2e-9a53-5b1d2d7a1e11")


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    jurisdiction: str
    topic: str
    text: str
    synthetic: bool = True
    reviewed: bool = False
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    point_id: str  # deterministic -> re-ingesting upserts instead of duplicating
    doc_id: str
    title: str
    jurisdiction: str
    topic: str
    index: int
    text: str
    synthetic: bool
    reviewed: bool


def _parse_bool(v: str) -> bool:
    return v.strip().lower() in {"true", "yes", "1"}


def parse_document(raw: str, fallback_id: str = "") -> Document:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
    if not m:
        raise ValueError(f"document {fallback_id!r} is missing frontmatter")
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    for required in ("id", "title", "jurisdiction", "topic"):
        if not meta.get(required):
            raise ValueError(f"document {fallback_id!r} missing '{required}'")
    known = {"id", "title", "jurisdiction", "topic", "synthetic", "reviewed"}
    return Document(
        id=meta["id"],
        title=meta["title"],
        jurisdiction=meta["jurisdiction"].upper(),
        topic=meta["topic"],
        text=m.group(2).strip(),
        synthetic=_parse_bool(meta.get("synthetic", "true")),
        reviewed=_parse_bool(meta.get("reviewed", "false")),
        extra={k: v for k, v in meta.items() if k not in known},
    )


def load_documents(directory: Path) -> list[Document]:
    docs = [parse_document(p.read_text(encoding="utf-8"), p.stem) for p in sorted(directory.glob("*.md"))]
    ids = [d.id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate document ids: {sorted(dupes)}")
    return docs


def chunk_text(text: str, max_chars: int = 900, overlap_sentences: int = 1) -> list[str]:
    """Sentence-window chunking. Short docs stay as one chunk."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    cur: list[str] = []
    for s in sentences:
        if cur and len(" ".join(cur + [s])) > max_chars:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_document(doc: Document, max_chars: int = 900) -> list[Chunk]:
    # Prepending the title gives short chunks enough context to be retrievable.
    return [
        Chunk(
            point_id=str(uuid.uuid5(_NAMESPACE, f"{doc.id}#{i}")),
            doc_id=doc.id,
            title=doc.title,
            jurisdiction=doc.jurisdiction,
            topic=doc.topic,
            index=i,
            text=t,
            synthetic=doc.synthetic,
            reviewed=doc.reviewed,
        )
        for i, t in enumerate(chunk_text(doc.text, max_chars))
    ]
