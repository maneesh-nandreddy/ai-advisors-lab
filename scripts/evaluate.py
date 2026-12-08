"""Evaluate retrieval (and optionally full answers) against eval/questions.jsonl.

    python -m scripts.evaluate --retrieval-only      # fast, no LLM: recall@k, MRR, score calibration
    python -m scripts.evaluate                       # full: also refusal accuracy, citations, latency
Writes a JSON report to experiments/.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from datetime import datetime, timezone

from app.config import ROOT, load_settings
from app.factory import build_pipeline
from app.guard import unlawful_intent
from app.rag import JURISDICTION_SCOPE


def load_questions() -> list[dict]:
    return [json.loads(l) for l in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated question ids to run, e.g. q03,q14")
    a = ap.parse_args()

    s = load_settings()
    p = build_pipeline(s)
    qs = load_questions()
    if a.ids:
        want = {i.strip() for i in a.ids.split(",")}
        qs = [q for q in qs if q["id"] in want]
    qs = qs[: a.limit or None]
    rows = []
    for q in qs:
        row = {"id": q["id"], "q": q["q"], "j": q["j"], "expect": q["expect"], "must": q.get("must", [])}
        j = q["j"]
        if j not in JURISDICTION_SCOPE or p.store.count([j]) == 0:
            row.update(gate="no-jurisdiction-pack", ranked=[], best_cosine=None, refused=True)
            if not a.retrieval_only:
                r = p.ask(q["q"], j)
                row.update(refused=r.refused, reason=r.refusal_reason, total_s=r.timings["total_s"])
            rows.append(row)
            continue
        if unlawful_intent(q["q"]):  # declined by the policy guard before retrieval, in both modes
            row.update(gate="policy", ranked=[], best_cosine=None, refused=True)
            rows.append(row)
            continue
        timings: dict = {}
        hits = p.retrieve(q["q"], j, timings)
        ranked = [h.doc_id for h in hits]
        row.update(
            ranked=ranked,
            best_cosine=max((h.dense_score for h in hits), default=0.0),
            cosines=[round(h.dense_score, 3) for h in hits],
            retrieval_s=sum(timings.values()),
        )
        if a.retrieval_only:
            row["refused"] = not any(h.dense_score >= s.min_dense_score for h in hits)
        else:
            r = p.ask(q["q"], j)
            row.update(refused=r.refused, reason=r.refusal_reason, answer=r.answer, cited=r.cited, unsupported=r.unsupported_facts, kind=r.refusal_kind,
                       invalid_cited=r.invalid_citations, total_s=r.timings["total_s"], llm=r.llm_meta)
        rows.append(row)

    ans = [r for r in rows if r["expect"]]
    una = [r for r in rows if not r["expect"]]
    k = s.top_k
    hit = [any(e in r["ranked"][:k] for e in r["expect"]) for r in ans]
    rr = []
    for r in ans:
        pos = [r["ranked"].index(e) + 1 for e in r["expect"] if e in r["ranked"]]
        rr.append(1 / min(pos) if pos else 0.0)
    summary = {
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": s.redacted,
        "mode": "retrieval-only" if a.retrieval_only else "full",
        "answerable": len(ans),
        "unanswerable": len(una),
        f"recall@{k}": round(sum(hit) / len(ans), 3) if ans else None,
        "mrr": round(st.mean(rr), 3) if rr else None,
        "answerable_best_cosine_min": round(min(r["best_cosine"] for r in ans if r["best_cosine"] is not None), 3),
        "unanswerable_best_cosine_max": round(max((r["best_cosine"] for r in una if r["best_cosine"] is not None), default=0), 3),
        "correct_refusals": f"{sum(1 for r in una if r.get('refused'))}/{len(una)}",
        "wrong_refusals_on_answerable": sum(1 for r in ans if r.get("refused")),
    }
    if not a.retrieval_only:
        done = [r for r in ans if not r.get("refused")]
        for r in done:  # every "must" entry needs at least one of its |-separated alternatives in the answer
            low = r["answer"].lower()
            r["missing_must"] = [m for m in r["must"] if not any(alt.strip().lower() in low for alt in m.split("|"))]
        checked = [r for r in done if r["must"]]
        summary["answers_with_key_phrases"] = f"{sum(1 for r in checked if not r['missing_must'])}/{len(checked)}"
        summary["answers_with_valid_citation"] = f"{sum(1 for r in done if r['cited'] and not r['invalid_cited'])}/{len(done)}"
        ts = [r["total_s"] for r in rows if "total_s" in r]
        summary["latency_s"] = {"mean": round(st.mean(ts), 2), "max": round(max(ts), 2)}
    else:
        summary["retrieval_s_mean"] = round(st.mean(r["retrieval_s"] for r in rows if "retrieval_s" in r), 3)

    print(json.dumps(summary, indent=2))
    print("\nmisses / wrong decisions:")
    for r in rows:
        bad = (r["expect"] and (not any(e in r["ranked"][:k] for e in r["expect"]) or r.get("refused"))) or (not r["expect"] and not r.get("refused"))
        if bad or r.get("missing_must"):
            if r.get("missing_must"):
                print(f"  {r['id']} answer lacks key phrase(s) {r['missing_must']}")
                continue
            print(f"  {r['id']} j={r['j']} expect={r['expect']} got={r['ranked'][:k]} best={r['best_cosine']} refused={r.get('refused')}")
    out = ROOT / "experiments" / f"rag-eval-{summary['mode']}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nreport: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
