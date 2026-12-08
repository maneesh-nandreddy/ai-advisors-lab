"""Latency benchmark against a RUNNING server (so it measures the warm path, not process start-up).

    uvicorn app.server:app --port 8001 &
    python -m scripts.bench                 # eval questions, streamed, two passes (2nd shows the cache)

Reports p50/p95 for time-to-first-token and total time, plus per-stage medians from the server's timings.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time

import requests

from scripts.evaluate import load_questions


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else float("nan")


def run_once(base: str, q: dict) -> dict:
    t0 = time.perf_counter()
    first, done = None, None
    with requests.post(f"{base}/ask/stream", json={"question": q["q"], "jurisdiction": q["j"]}, stream=True, timeout=300) as r:
        r.raise_for_status()
        event = None
        for line in r.iter_lines(decode_unicode=True):
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                if event == "token" and first is None:
                    first = time.perf_counter() - t0
                if event == "done":
                    done = json.loads(line.split(":", 1)[1])
    return {"ttft": first, "total": time.perf_counter() - t0, "done": done}


def summarize(label: str, rows: list[dict]) -> None:
    tot = [r["total"] for r in rows]
    tt = [r["ttft"] for r in rows if r["ttft"] is not None]
    print(f"\n{label}: n={len(rows)} refused={sum(r['done']['refused'] for r in rows)} cached={sum(r['done']['cached'] for r in rows)}")
    print(f"  total   p50={pct(tot, .5):6.2f}s  p95={pct(tot, .95):6.2f}s  max={max(tot):6.2f}s")
    if tt:
        print(f"  1st tok p50={pct(tt, .5):6.2f}s  p95={pct(tt, .95):6.2f}s   (answers streamed: {len(tt)})")
    stages: dict[str, list[float]] = {}
    for r in rows:
        for k, v in r["done"]["timings"].items():
            stages.setdefault(k, []).append(v)
    print("  stage medians: " + "  ".join(f"{k.removesuffix('_s')}={st.median(v):.2f}" for k, v in stages.items() if k != "total_s"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    qs = [q for q in load_questions() if q["j"] != "DE"][: a.limit or None]
    summarize("pass 1 (cold cache, warm models)", [run_once(a.base, q) for q in qs])
    summarize("pass 2 (repeat questions)", [run_once(a.base, q) for q in qs])


if __name__ == "__main__":
    main()
