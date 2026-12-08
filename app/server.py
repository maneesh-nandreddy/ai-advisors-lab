"""HTTP service around the RAG pipeline: one warm process instead of a cold start per question.

    uvicorn app.server:app --port 8001

POST /ask         full JSON answer
POST /ask/stream  Server-Sent Events: sources -> token* -> done (or error)
GET  /health      checks Ollama and Qdrant
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Iterator

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.factory import build_pipeline
from app.rag import JURISDICTION_SCOPE, RagPipeline, RagResult

log = logging.getLogger("advisors")
DISCLAIMER = "Synthetic, unreviewed reference data; not legal advice."
UNAVAILABLE = "The answer service is temporarily unavailable. Please try again shortly."


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    jurisdiction: str | None = Field(default=None, max_length=16)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v

    @field_validator("jurisdiction")
    @classmethod
    def _norm(cls, v: str | None) -> str | None:
        return v.strip().upper() or None if v else None


def serialize(r: RagResult) -> dict:
    return {
        "answer": r.answer,
        "refused": r.refused,
        "refusal_kind": r.refusal_kind or None,
        "refusal_reason": r.refusal_reason or None,
        "jurisdiction": r.jurisdiction,
        "sources": [
            {"n": i, "doc_id": h.doc_id, "title": h.title, "jurisdiction": h.jurisdiction,
             "similarity": round(h.dense_score, 3), "cited": i in r.cited}
            for i, h in enumerate(r.sources, 1)
        ],
        "confidence": {"best_similarity": round(r.best_similarity, 3), "cited": None if r.refused else bool(r.cited),
                       "invalid_citations": r.invalid_citations, "unsupported_facts": r.unsupported_facts},
        "timings": {k: round(v, 3) for k, v in r.timings.items()},
        "cached": r.cached,
        "disclaimer": DISCLAIMER,
    }


def _log(r: RagResult) -> None:
    log.info("ask jurisdiction=%s refused=%s kind=%s cached=%s best=%.2f total=%.2fs timings=%s",
             r.jurisdiction, r.refused, r.refusal_kind or "-", r.cached, r.best_similarity,
             r.timings.get("total_s", 0), {k: round(v, 2) for k, v in r.timings.items()})


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if getattr(app.state, "pipeline", None) is None:  # tests inject a fake one
        app.state.pipeline = build_pipeline()
        try:
            log.info("warm-up: %s", {k: round(v, 2) for k, v in app.state.pipeline.warmup().items()})
        except Exception as e:  # serve anyway; /health will say what is down
            log.warning("warm-up failed (%s): %s", type(e).__name__, e)
    yield


app = FastAPI(title="AI advisors RAG", version="0.2.0", lifespan=lifespan)


def _pipeline() -> RagPipeline:
    return app.state.pipeline


def _unavailable(exc: Exception) -> HTTPException:
    log.error("dependency failure: %s: %s", type(exc).__name__, exc)
    return HTTPException(status_code=503, detail=UNAVAILABLE)


_DEP_ERRORS = (requests.RequestException, ConnectionError, TimeoutError, RuntimeError)


def _check_jurisdiction(j: str | None) -> None:
    if j is not None and j not in JURISDICTION_SCOPE:
        raise HTTPException(status_code=422, detail=f"unknown jurisdiction '{j}'; use one of {sorted(JURISDICTION_SCOPE)}")


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    _check_jurisdiction(req.jurisdiction)
    try:
        r = _pipeline().ask(req.question, req.jurisdiction)
    except _DEP_ERRORS as e:
        raise _unavailable(e)
    except Exception as e:  # qdrant client raises its own types
        if type(e).__module__.startswith("qdrant_client") or type(e).__module__.startswith("httpx"):
            raise _unavailable(e)
        raise
    _log(r)
    return serialize(r)


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    _check_jurisdiction(req.jurisdiction)

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def gen() -> Iterator[str]:
        try:
            for ev in _pipeline().ask_stream(req.question, req.jurisdiction):
                if ev["type"] == "token":
                    yield sse("token", {"text": ev["text"]})
                elif ev["type"] == "sources":
                    yield sse("sources", {"sources": [{"n": i, "doc_id": h.doc_id, "title": h.title}
                                                      for i, h in enumerate(ev["sources"], 1)]})
                else:
                    _log(ev["result"])
                    yield sse("done", serialize(ev["result"]))
        except Exception as e:
            log.error("stream failure: %s: %s", type(e).__name__, e)
            yield sse("error", {"detail": UNAVAILABLE})

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/health")
def health() -> dict:
    p, out = _pipeline(), {}
    try:
        r = p.chat.http.get(f"{p.s.ollama_base_url}/api/tags", timeout=3)  # type: ignore[attr-defined]
        names = {m["name"] for m in r.json().get("models", [])}
        out["ollama"] = {"ok": r.ok, "chat_model": p.s.chat_model in names, "embed_model": p.s.embed_model in names}
    except Exception as e:
        out["ollama"] = {"ok": False, "error": type(e).__name__}
    try:
        out["qdrant"] = {"ok": p.store.client.collection_exists(p.s.collection)}
    except Exception as e:
        out["qdrant"] = {"ok": False, "error": type(e).__name__}
    ok = out["ollama"].get("ok") and out["qdrant"].get("ok")
    out["status"] = "ok" if ok else "degraded"
    return out
