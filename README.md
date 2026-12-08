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
