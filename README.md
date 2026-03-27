# Semantic Cache Demo

Banking Basics semantic caching demo using FastAPI + React + OpenAI + RedisVL.

## What is included
- FastAPI backend with endpoints:
  - `POST /chat`
  - `POST /session/new`
  - `GET /metrics/session/{id}`
  - `GET /metrics/cumulative`
  - `GET /script/next`
  - `GET /export`
- React frontend (`frontend-react`):
  - Chat UI with cache-vs-LLM source badges
  - KPI dashboard (latency, cost, hits, misses, savings)
  - Candidate buffer inspector and one-click candidate promotion
  - Curated FAQ explorer and metadata-aware cache inspector
- Legacy Streamlit frontend remains in `frontend/app.py`
- Scripted 8-prompt Banking Basics runbook
- Curated Banking Basics corpus in `data/faq_corpus.json`
- Architecture slide source in `assets/architecture_slide.md`
- Tests for cache scope and shadow-mode savings

## Run locally
1. Install dependencies:
   - `uv sync`
2. Start backend:
   - `uv run uvicorn backend.app.main:app --reload`
3. Start React frontend in another terminal:
   - `cd frontend-react`
   - `cp .env.example .env` (optional)
   - `npm install`
   - `npm run dev`
4. Open React URL (usually `http://127.0.0.1:5173`).

### Legacy Streamlit (optional)
- `uv run streamlit run frontend/app.py`

## Seed + warmup (CLI)
- Seed synthetic policies:
  - `uv run python backend/scripts/seed_policies.py`
- Warm semantic cache:
  - `uv run python backend/scripts/warm_cache.py`

## Config
Copy `.env.example` to `.env` and set values as needed.

- `OPENAI_API_KEY`: required for model calls.
- `REDIS_URL`: Redis connection string. If RedisVL is unavailable, app falls back to in-memory semantic cache.
- Pricing values are used for estimated USD cost metrics.
- `LOG_LEVEL` controls backend logging verbosity.

## Notes
- `Semantic Caching OFF` runs in shadow mode: no cache serving, but potential savings are tracked.
- Cache serving is global with profile-aware metadata filtering.
- On cache miss, app calls LLM and writes a candidate record (not directly into curated cache).
- Curated cache is seeded on backend startup and logged.
- API admin endpoints:
  - `POST /admin/seed-policies`
  - `POST /admin/cache/seed-faq`
  - `GET /admin/cache/entries`
  - `GET /admin/candidates`
  - `POST /admin/candidates/{id}/promote`
  - `POST /admin/warm-cache`
  - `GET /admin/warmup-status`
  - `GET /admin/policies`
  - `GET /admin/faqs`
  - `GET /admin/query-responses`
- Run tests with: `uv run pytest -q`
# semantic-cache-demo
