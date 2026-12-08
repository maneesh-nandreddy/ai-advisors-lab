# Development plan — AI Advisors Lab

Source: Notion "AI Advisors Project Documentation V1.0" (pages 00–14) and "AI Advisors R&D PoC V1.0" (pages 00–07).

## Two tracks (do not mix them)
- **R&D track (this repo):** independent Python/Streamlit lab, AI-R00..R10. Only AI-R00 + AI-R01 are assigned. Next stage needs reviewer acceptance.
- **Product track (IncorpOS app, TypeScript/Express/Prisma):** AI-P00..P10 packages. AI-P00 is a read-only repo assessment, not started.

## Now: AI-R00 / AI-R01
1. Reviewer sign-off on provider, model ID and budget (proposed $50, alert is not a hard cap) and scoped dev API key.
2. One live API call (sanitized capture). Record model ID, rates, date.
3. Freeze requirements, second developer reproduces setup from README.
4. Run experiments E01–E10 (+E11/E12 optional) in `experiments/`, using the record template. Mock E09/E10 failures, do not spend to trigger them.
5. Report (Notion page 06 template), commit hash, short demo.
Done = DoD checklist on Notion R&D page 01.

## Done on branch feature/qdrant-qwen-rag (exploratory, ahead of the gated R03 plan)
Qdrant Cloud + Qwen3 (Ollama) RAG over a synthetic corpus: hybrid retrieval, jurisdiction gate, citations, eval harness, offline tests. See README. R03 proper (15-20 *official* sources, none/keyword/semantic comparison) still needs reviewer approval and real sources.

## Later, gated (reviewer issues each)
R02 two advisor instruction files, one model function · R03 RAG over 15-20 official sources (compare none/keyword/semantic) · R04 jurisdiction (US fed/WY/DE, limited SG/UK, no silent US fallback) · R05 history + synthetic profiles · R06 structured output/tools · R07 policy/injection tests · R08 model comparison · R09 FastAPI contract · R10 handoff.

## Product-track groundwork (IncorpOS backend), after AI-P00
Feature flag + staff-only gate, AI gateway (server-side authz, tenant resolved server-side), enforce ai_lawyer.access (+ cofounder) entitlements and quotas, conversations/usage tables, pgvector check on Neon, rate limiting and trust proxy.

## Open decisions / risks
- Provider is assumed OpenAI by the guide; confirm. Quickstart model ID in the guide (gpt-6.2-astra) is only an example.
- Notion pages are "unverified" and the legal/regulatory content is explicitly unreviewed. Never ship answers as verified legal info.
- Naming "AI Startup Lawyer" carries legal risk (ADR-020); plan names/entitlements must be reconciled with the live catalog (ADR-021).
- Benchmarks (150 cases, 95% gate) are proposals, not run.
