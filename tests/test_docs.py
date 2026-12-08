import pytest

from app.config import ROOT
from app.docs import chunk_document, chunk_text, load_documents, parse_document

RAW = "---\nid: a-1\ntitle: T\njurisdiction: sg\ntopic: x\n---\nHello world."


def test_parse_document_normalises_jurisdiction_and_defaults_to_unreviewed():
    d = parse_document(RAW)
    assert (d.id, d.jurisdiction, d.synthetic, d.reviewed) == ("a-1", "SG", True, False)


def test_parse_document_requires_frontmatter_and_fields():
    with pytest.raises(ValueError):
        parse_document("no frontmatter")
    with pytest.raises(ValueError):
        parse_document("---\nid: a\ntitle: T\ntopic: x\n---\nbody")  # no jurisdiction


def test_chunk_text_keeps_short_text_whole_and_splits_long_with_overlap():
    assert chunk_text("Short.") == ["Short."]
    long = " ".join(f"Sentence number {i} is here." for i in range(60))
    parts = chunk_text(long, max_chars=200, overlap_sentences=1)
    assert len(parts) > 3 and all(len(p) <= 260 for p in parts)
    assert parts[0].split(". ")[-1][:8] in parts[1]  # last sentence repeats at the start of next chunk


def test_point_ids_are_deterministic_so_reingest_upserts():
    d = parse_document(RAW)
    assert [c.point_id for c in chunk_document(d)] == [c.point_id for c in chunk_document(d)]


def test_bundled_synthetic_corpus_is_valid_and_clearly_labelled():
    docs = load_documents(ROOT / "data" / "synthetic")
    assert len(docs) >= 15
    assert len({d.id for d in docs}) == len(docs)
    assert all(d.synthetic and not d.reviewed for d in docs), "synthetic data must never be marked reviewed"
    assert {"GENERAL", "US-FED", "US-DE", "US-WY", "SG", "UK"} <= {d.jurisdiction for d in docs}
