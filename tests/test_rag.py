import hashlib
import math
import re

import pytest
from qdrant_client import QdrantClient

from app.config import ROOT, Settings
from app.docs import chunk_document, load_documents
from app.rag import RagPipeline, build_prompt, missing_salient_terms, parse_citations
from app.store import VectorStore

DIM = 128


def _tokens(text):
    return re.findall(r"[a-z0-9()]+", text.lower())


def _h(tok, mod):
    return int(hashlib.md5(tok.encode()).hexdigest(), 16) % mod


class FakeEmbedder:
    def _vec(self, text):
        v = [0.0] * DIM
        for t in _tokens(text):
            v[_h(t, DIM)] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeSparse:
    def _enc(self, text):
        counts = {}
        for t in _tokens(text):
            counts[_h(t, 100000)] = counts.get(_h(t, 100000), 0) + 1.0
        return list(counts), list(counts.values())

    def encode_documents(self, texts):
        return [self._enc(t) for t in texts]

    def encode_query(self, text):
        return self._enc(text)


def settings(**kw):
    base = dict(qdrant_url="", qdrant_api_key=None, collection="t", ollama_base_url="", embed_model="", chat_model="",
                top_k=4, min_dense_score=0.2, max_context_chars=6000, chat_num_ctx=4096, chat_max_tokens=100,
                request_timeout=1)
    base.update(kw)
    return Settings(**base)


@pytest.fixture(scope="module")
def store():
    s = VectorStore(QdrantClient(":memory:"), "t")
    s.ensure_collection(DIM)
    chunks = [c for d in load_documents(ROOT / "data" / "synthetic") for c in chunk_document(d)]
    s.upsert(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]), FakeSparse().encode_documents([c.text for c in chunks]))
    return s


def pipeline(store, reply="Answer [1].", **kw):
    calls = []

    def chat(system, user):
        calls.append((system, user))
        return {"text": reply, "meta": {"load_s": 0, "prompt_eval_s": 0, "generation_s": 0, "ollama_total_s": 0,
                                         "prompt_tokens": 1, "output_tokens": 1}}

    p = RagPipeline(settings(**kw), store, FakeEmbedder(), FakeSparse(), chat)
    p.calls = calls
    return p


def test_reingest_is_idempotent(store):
    n = store.count()
    chunks = [c for d in load_documents(ROOT / "data" / "synthetic") for c in chunk_document(d)]
    store.upsert(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]), FakeSparse().encode_documents([c.text for c in chunks]))
    assert store.count() == n


def test_sg_scope_never_returns_us_documents(store):
    p = pipeline(store)
    hits = p.retrieve("Do I need an EIN from the IRS?", "SG", {})
    assert hits and all(h.jurisdiction in {"SG", "GENERAL"} for h in hits)


def test_us_state_scope_includes_federal_and_general(store):
    hits = pipeline(store).retrieve("EIN for tax filing", "US-DE", {})
    assert "usfed-ein" in [h.doc_id for h in hits]


def test_unknown_jurisdiction_refuses_without_calling_the_model(store):
    p = pipeline(store)
    r = p.ask("How do I incorporate a GmbH?", "DE")
    assert r.refused and "no reference pack" in r.refusal_reason and p.calls == []


def test_low_similarity_refuses_without_calling_the_model(store):
    p = pipeline(store, min_dense_score=0.99)
    r = p.ask("What is the weather in Paris?", "GENERAL")
    assert r.refused and p.calls == []


def test_grounded_answer_cites_valid_sources(store):
    p = pipeline(store, reply="A director must be ordinarily resident [1].")
    r = p.ask("Do I need a director resident in Singapore?", "SG")
    assert not r.refused and r.cited == [1] and r.invalid_citations == []
    assert "SOURCES:" in p.calls[0][1] and "ONLY from" in p.calls[0][0]


def test_model_saying_insufficient_context_becomes_a_refusal(store):
    r = pipeline(store, reply="INSUFFICIENT_CONTEXT").ask("Do I need a director resident in Singapore?", "SG")
    assert r.refused and "insufficient" in r.refusal_reason


def test_parse_citations_flags_out_of_range_numbers():
    assert parse_citations("a [1] b [3] c [7]", 3) == ([1, 3], [7])
    assert parse_citations("no cites", 3) == ([], [])


def test_prompt_respects_context_budget_but_keeps_at_least_one_source(store):
    hits = pipeline(store).retrieve("company records", "GENERAL", {})
    prompt, used = build_prompt("q", hits, max_chars=10)
    assert len(used) == 1 and prompt.count("[1]") >= 1


def test_empty_question_is_refused(store):
    assert pipeline(store).ask("   ", "SG").refused


def test_question_naming_a_term_absent_from_sources_is_refused_without_the_model(store):
    p = pipeline(store, min_dense_score=0.0)
    r = p.ask("Do I need an EIN for my Singapore company?", "SG")
    assert r.refused and "EIN" in r.refusal_reason and p.calls == []


def test_salient_term_check_accepts_terms_that_are_covered(store):
    hits = pipeline(store).retrieve("Do I need an EIN?", "US-FED", {})
    assert missing_salient_terms("Do I need an EIN?", hits) == []
    assert missing_salient_terms("What is the 83(b) deadline?", pipeline(store).retrieve("83(b) election", "US-FED", {})) == []
    assert missing_salient_terms("WHAT IS AN EIN", []) == []  # shouting is not a salient term
