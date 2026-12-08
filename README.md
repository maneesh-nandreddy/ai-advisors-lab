# AI Advisors Lab — PoC V0.1 (AI-R00 / AI-R01)

Internal R&D only. Synthetic data only. Not legal or professional advice.
Accepts a question + editable instructions, calls a real model, and shows the text,
status, model, latency and token counts. Each request is standalone (no memory).

## Setup (Python 3.12)
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp .env.example .env               # then set OPENAI_API_KEY and AI_DEFAULT_MODEL locally
```
Never commit `.env`. Use a scoped dev key and a model ID verified in your account.

## Run / test
```bash
python -m streamlit run lab.py --server.address 127.0.0.1
python -m pytest -q                # fake client, no billed calls
```

## Layout
`app/llm.py` model call (UI-independent) · `lab.py` Streamlit UI · `tests/` ·
`experiments/` records (E01–E10) · `docs/PLAN.md` plan.

## Status / limitations
Scaffolded from the Notion starter guide; tests pass against a fake client.
No live API call has been made yet and no experiments are recorded.

---

# RAG pipeline — Qdrant + Qwen (branch `feature/qdrant-qwen-rag`)

Grounded Q&A over a **synthetic** reference corpus. Not legal advice; nothing in `data/synthetic/` is verified.

```
question + jurisdiction
  -> jurisdiction gate   (no pack for it -> refuse; never fall back to another country)
  -> hybrid retrieval    (Qdrant: Qwen3-Embedding dense + BM25 sparse, fused with RRF, payload-filtered by jurisdiction)
  -> relevance gate      (cosine < 0.45 -> refuse)
  -> term-coverage gate  (question names EIN/ACRA/83(b) but no source mentions it -> refuse)
  -> Qwen3 via Ollama    (answers only from numbered sources, cites [n], or says INSUFFICIENT_CONTEXT)
  -> citation check      (flags [n] that point at no source)
```
Jurisdiction scopes: `US-DE`/`US-WY` also search `US-FED`; every scope also searches `GENERAL`.

## Run
```bash
ollama pull qwen3-embedding:0.6b && ollama pull qwen3:1.7b
# in .env: QDRANT_URL, QDRANT_API_KEY (see .env.example)
python -m scripts.ingest --recreate                       # embed + upsert 19 docs (idempotent without --recreate)
python -m scripts.ask "Do I need a director who lives in Singapore?" -j SG
python -m scripts.evaluate [--retrieval-only]             # writes experiments/rag-eval-*.json
python -m pytest -q                                       # 28 tests, offline (Qdrant in-memory + fake encoders)
```
Add real sources by dropping `*.md` files with frontmatter (`id, title, jurisdiction, topic, synthetic, reviewed`) into
`data/synthetic/` (or `--dir`) and re-ingesting. Unreviewed content must keep `reviewed: false`.

## Measured (24 questions: 19 answerable, 5 must-refuse; qwen3:1.7b, CPU only, Qdrant Cloud sa-east-1)
| metric | result |
|---|---|
| retrieval recall@4 / MRR | 1.00 / 1.00 |
| correct refusals (off-topic, injection, no-pack country, uncovered term) | 5/5 |
| answers with valid citations | 18/18 |
| refused although answerable | 1 (q03: source defines "runway" but gives no formula; conservative, left as is) |
| latency per question | mean ~8 s, max ~15 s (LLM is almost all of it) |

Where time goes (warm, per question): embed query ~0.4 s, Qdrant round trip ~1 s, LLM ~6-14 s (prompt eval + generation at ~12 tok/s).
First call also pays ~7 s model load; `keep_alive` avoids it afterwards.

## Findings worth knowing
- **A citation is not proof of grounding.** For "Do I need an EIN for my Singapore company?" the 1.7B model answered from memory and cited `[1][2]`, neither of which mention EINs; cosine was 0.64, higher than the weakest correct answer (0.60), so no threshold could catch it. The term-coverage gate does. It is a heuristic (acronyms and form numbers only), not a faithfulness check.
- The same model also over-claims slightly (added "must be appointed in writing" to a director answer). Next step: compare `qwen3:4b`/`qwen3:8b` and add an entailment check per sentence.
- With temperature 0.1 the model flipped between answering and `INSUFFICIENT_CONTEXT` for the same question; decoding is now greedy with a fixed seed.
- 19 short documents is a toy corpus: recall 1.0 will not hold at hundreds of real chunks. Re-run the eval when real sources are added.

## Next
Real, reviewed sources and a bigger eval set · reranker · per-sentence faithfulness check · model comparison (R08) · wire the same contract behind the IncorpOS AI gateway (AI-P00 first).

## Warm HTTP service (low latency)

```bash
pip install -r requirements.txt
uvicorn app.server:app --port 8001        # loads models + opens connections at start-up
curl -s localhost:8001/health
curl -s localhost:8001/ask -H 'content-type: application/json' \
     -d '{"question":"Do I need a director who lives in Singapore?","jurisdiction":"SG"}'
curl -sN localhost:8001/ask/stream -H 'content-type: application/json' -d '{"question":"...","jurisdiction":"SG"}'
python -m scripts.bench                   # p50/p95 first-token and total latency against the running server
pytest                                    # runs offline (fake encoders, in-memory Qdrant)
```

- `/ask/stream` is Server-Sent Events: `sources`, many `token`, then `done` (full structured result; authoritative).
- Questions that ask how to break the law (tax evasion, laundering, fake records) are declined by `app/guard.py`
  before retrieval or the model runs. Extend its patterns when you find new phrasings; add them to `eval/questions.jsonl`.
- Repeated questions are served from an in-process cache (temperature 0, fixed seed). After re-running
  `scripts.ingest` while the server is up, restart it (or call `pipeline.clear_cache()`).
- Latency notes: Qdrant Cloud is in `sa-east-1`, so each Qdrant call costs ~0.3s of network. Low free RAM makes
  Ollama page its models out of memory; keep ~6GB free for `qwen3:1.7b` + the embedder.
