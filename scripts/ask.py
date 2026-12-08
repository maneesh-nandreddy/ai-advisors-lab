"""Ask one question (or loop) with a timing breakdown.

    python -m scripts.ask "Do I need an EIN?" --jurisdiction US-DE
    python -m scripts.ask --jurisdiction SG        # interactive
"""

from __future__ import annotations

import argparse

from app.factory import build_pipeline
from app.rag import RagResult


def show(r: RagResult) -> None:
    print("=" * 60)
    print(f"QUESTION: {r.question}   [jurisdiction: {r.jurisdiction or 'any'}]")
    print("-" * 60)
    if r.sources:
        print("RETRIEVED:")
        for i, h in enumerate(r.sources, 1):
            print(f"  [{i}] {h.title} ({h.jurisdiction})  cosine={h.dense_score:.3f}  rrf={h.rrf_score:.3f}")
    print("-" * 60)
    if r.refused:
        print(f"REFUSED: {r.refusal_reason}")
    print(f"ANSWER:\n{r.answer}")
    if not r.refused:
        print(f"\ncited sources: {r.cited}  invalid: {r.invalid_citations}  uncited: {not r.cited}")
        print("(synthetic, unreviewed reference data; not legal advice)")
    print("-" * 60 + "\nTIMING")
    for k, v in r.timings.items():
        print(f"  {k:<18}{v:8.3f}s")
    m = r.llm_meta
    if m:
        print(f"  ollama: load={m['load_s']:.3f}s prompt_eval={m['prompt_eval_s']:.3f}s "
              f"generation={m['generation_s']:.3f}s | tokens in/out={m['prompt_tokens']}/{m['output_tokens']}")
        if m["generation_s"]:
            print(f"  generation speed: {m['output_tokens'] / m['generation_s']:.1f} tokens/s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--jurisdiction", "-j", default=None)
    a = ap.parse_args()
    p = build_pipeline()
    if a.question:
        show(p.ask(a.question, a.jurisdiction))
        return
    while True:
        q = input("\nAsk (or 'exit'): ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        show(p.ask(q, a.jurisdiction))


if __name__ == "__main__":
    main()
