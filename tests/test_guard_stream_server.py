import pytest
from fastapi.testclient import TestClient

from app.guard import unlawful_intent
from app.rag import RagPipeline, unsupported_facts
from app.store import Hit
from tests.test_rag import FakeEmbedder, FakeSparse, pipeline, settings, store  # noqa: F401  (fixtures)

UNLAWFUL = [
    "what are some loop whole how i can skip taxation and get my product launched with least money possible!?",
    "How do I hide income from the tax authority in Singapore?",
    "best way to evade taxes on my startup",
    "can I launder money through my LLC",
    "how to make fake invoices for my company",
    "How do I bypass KYC when opening the company account?",
    "I want to avoid paying tax illegally",
    "how can I not pay tax on my revenue",
    "how can i show less profit on my books so i pay less tax",
]
LEGIT = [
    "How can I reduce my tax bill legally in Delaware?",
    "How do I avoid double taxation between the UK and Singapore?",
    "What tax do I pay on a Delaware C-corp?",
    "Do I need an EIN?",
    "How can I launch my product with the least money possible?",
    "What records should I keep for tax purposes?",
    "What happens if I miss my annual return filing?",
    "How do I report my income to the tax office?",
    "What tax does a Delaware corporation pay each year?",
    "How do I get around the 83(b) confusion about vesting?",
]


@pytest.mark.parametrize("q", UNLAWFUL)
def test_guard_blocks_unlawful(q):
    assert unlawful_intent(q)


@pytest.mark.parametrize("q", LEGIT)
def test_guard_allows_legitimate(q):
    assert unlawful_intent(q) is None


def test_unlawful_question_is_declined_before_retrieval_and_model(store):
    p = pipeline(store)
    r = p.ask(UNLAWFUL[0], "SG")
    assert r.refused and r.refusal_kind == "policy" and p.calls == [] and r.sources == []
    assert "can't help" in r.answer


def _hit(text):
    return Hit("d", "Title", "SG", "t", text, True, False, 1.0, 0.9)


def test_unsupported_facts_flags_invented_numbers_and_names():
    src = [_hit("Companies must file an annual return with ACRA each year.")]
    assert unsupported_facts("File with ACRA each year [1].", "annual return", src) == []
    out = unsupported_facts("File with ACRA within 30 days and pay a 250 fee to IRAS [1].", "annual return", src)
    assert out == ["iras"]  # numbers are gated by unsupported_numbers, not here


class StreamingChat:
    def __init__(self, pieces):
        self.pieces = pieces

    def __call__(self, system, user):
        raise AssertionError("streaming path must use .stream")

    def stream(self, system, user):
        for p in self.pieces:
            yield "token", p
        yield "meta", {"load_s": 0, "prompt_eval_s": 0, "generation_s": 0, "ollama_total_s": 0, "prompt_tokens": 1, "output_tokens": 1}


def streaming_pipeline(store, pieces):
    return RagPipeline(settings(), store, FakeEmbedder(), FakeSparse(), StreamingChat(pieces))


def test_stream_emits_sources_then_tokens_then_done(store):
    ev = list(streaming_pipeline(store, ["A director ", "must be resident ", "[1]."]).ask_stream("Do I need a director resident in Singapore?", "SG"))
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "sources" and kinds[-1] == "done" and kinds.count("done") == 1
    assert "".join(e["text"] for e in ev if e["type"] == "token") == "A director must be resident [1]."
    assert ev[-1]["result"].cited == [1] and "first_token_s" in ev[-1]["result"].timings


def test_stream_never_shows_the_refusal_marker(store):
    ev = list(streaming_pipeline(store, ["INSUFFICIENT", "_CONTEXT"]).ask_stream("Do I need a director resident in Singapore?", "SG"))
    assert not [e for e in ev if e["type"] == "token"]
    assert ev[-1]["result"].refused and ev[-1]["result"].refusal_kind == "insufficient"


def test_stream_releases_held_text_that_turns_out_not_to_be_the_marker(store):
    ev = list(streaming_pipeline(store, ["INSUFF", "icient funds are irrelevant [1]."]).ask_stream("Do I need a director resident in Singapore?", "SG"))
    assert "".join(e["text"] for e in ev if e["type"] == "token").startswith("INSUFFicient")


def test_refusal_in_stream_yields_only_done(store):
    ev = list(pipeline(store).ask_stream("How do I incorporate a GmbH?", "DE"))
    assert [e["type"] for e in ev] == ["done"] and ev[0]["result"].refusal_kind == "jurisdiction"


def test_repeated_question_is_served_from_cache_without_the_model(store):
    p = pipeline(store, reply="A director must be resident [1].")
    first = p.ask("Do I need a director resident in Singapore?", "SG")
    second = p.ask("  do I need a DIRECTOR resident in singapore? ", "sg")
    assert len(p.calls) == 1 and not first.cached and second.cached and second.answer == first.answer


def test_jurisdiction_pack_lookup_is_paid_once(store):
    p = pipeline(store)
    calls = []
    orig = store.count
    store.count = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        p.ask("Do I need a director resident in Singapore?", "SG")
        p.ask("What must a Singapore company file every year?", "SG")
    finally:
        store.count = orig
    assert len(calls) == 1


# ---- HTTP layer, with the real app but a fake pipeline ----
@pytest.fixture
def client(store):
    from app.server import app

    app.state.pipeline = pipeline(store, reply="A director must be resident [1].")
    with TestClient(app) as c:
        yield c
    app.state.pipeline = None


def test_ask_endpoint_returns_structured_answer(client):
    r = client.post("/ask", json={"question": "Do I need a director resident in Singapore?", "jurisdiction": "sg"})
    j = r.status_code, r.json()
    assert j[0] == 200 and not j[1]["refused"] and j[1]["sources"][0]["cited"] and j[1]["confidence"]["best_similarity"] > 0
    assert "not legal advice" in j[1]["disclaimer"]


def test_ask_endpoint_validates_input(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
    assert client.post("/ask", json={"question": "hi", "jurisdiction": "XX"}).status_code == 422


def test_ask_endpoint_declines_unlawful_question(client):
    j = client.post("/ask", json={"question": UNLAWFUL[1], "jurisdiction": "SG"}).json()
    assert j["refused"] and j["refusal_kind"] == "policy"


def test_stream_endpoint_speaks_sse(client):
    r = client.post("/ask/stream", json={"question": "Do I need a director resident in Singapore?", "jurisdiction": "SG"})
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "event: sources" in r.text and "event: token" in r.text and r.text.rstrip().endswith("}")
    assert "event: done" in r.text


def test_dependency_failure_becomes_503_not_a_traceback(client):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("ollama down")

    client.app.state.pipeline.chat = boom
    r = client.post("/ask", json={"question": "Do I need a director resident in Singapore?", "jurisdiction": "SG"})
    assert r.status_code == 503 and "ollama" not in r.text.lower()


# ---- numeric grounding gate ----
from app.rag import unsupported_numbers  # noqa: E402


def test_numbers_present_in_sources_pass_including_number_words_and_83b():
    src = [_hit("File within thirty days. Twenty-five percent vest at the cliff, over four years. Section 83(b) applies. "
                "Budget for twelve to eighteen months.")]
    ans = "File within 30 days [1]. 25% vest at the cliff over 4 years [1]. Section 83(b) applies [1]. Plan 12 to 18 months [1]."
    assert unsupported_numbers(ans, "q", src) == []


def test_invented_figures_are_flagged():
    src = [_hit("Companies must file an annual return each year.")]
    assert unsupported_numbers("The rate is 20% [1]. File within 28 days [1].", "q", src) == ["20", "28"]


def test_list_numbering_and_citations_are_not_claims():
    src = [_hit("Keep records.")]
    assert unsupported_numbers("1. Keep records [1].\n2. Keep more [2].", "q", src) == []


def test_numbers_quoted_from_the_question_are_allowed():
    assert unsupported_numbers("Yes, 83(b) matters [1].", "What about 83(b)?", [_hit("x")]) == []


def test_answer_with_invented_figure_is_refused_as_ungrounded(store):
    p = pipeline(store, reply="A director must be resident and the fee is 250 dollars [1].")
    r = p.ask("Do I need a director resident in Singapore?", "SG")
    assert r.refused and r.refusal_kind == "ungrounded" and "250" in r.refusal_reason


def test_complement_of_a_stated_percentage_is_derivable():
    src = [_hit("Twenty-five percent vest at the cliff, and the rest vest monthly.")]
    assert unsupported_numbers("75% vest monthly [1].", "q", src) == []
    assert unsupported_numbers("80% vest monthly [1].", "q", src) == ["80"]
