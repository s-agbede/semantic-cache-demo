# HR Semantic Cache Demo

Single-server HR chatbot demo with FastAPI (API/control plane) + React `/ui`, OpenAI, and RedisVL semantic caching.

## Quickstart
1. Create env file:
   - `cp .env.example .env`
   - Set `OPENAI_API_KEY` in `.env` (required).
2. Start full stack in dev mode (hot-reload backend edits):
   - `./workshop_up.sh`
   - This command always runs `docker compose down` first, then `docker compose up --build`.
   - If you want a different app port: `APP_PORT=8010 ./workshop_up.sh`
3. Open:
   - UI: `http://127.0.0.1:<APP_PORT>/ui`
   - Root redirect: `http://127.0.0.1:<APP_PORT>/` -> `/ui`
   - RedisInsight: `http://127.0.0.1:5540`

Backend edit loop for workshop:
- Start once with `./workshop_up.sh`
- Edit `backend/*`
- Refresh browser (uvicorn reload picks up changes automatically)

## Runtime Flow
- Curated FAQ entries are auto-seeded into semantic cache at startup.
- Per request: semantic cache lookup -> LLM on miss -> optional writeback.
- RAG is enabled by default (`ENABLE_HR_RAG=true`); `hr_policies.md` is chunked, embedded, and indexed in RedisVL. Miss-path retrieval uses RedisVL vector search before LLM generation.

## API Endpoints
- `POST /chat`
- `POST /chat/stream` (SSE stream with live stage/tool activity + final response event)
- `POST /session/new`
- `GET /metrics/session/{session_id}`
- `GET /metrics/cumulative`
- `GET /export`
- `POST /admin/cache/seed-faq`
- `GET /admin/cache/status`
- `POST /admin/cache/init`
- `POST /admin/cache/add-entry`
- `GET /admin/cache/entries`
- `GET /admin/cache-threshold`
- `POST /admin/cache-threshold`
- `POST /admin/cache/similarity`
- `GET /admin/cache/similarity/models`
- `GET /admin/cache/live-writeback`
- `POST /admin/cache/live-writeback`
- `GET /admin/rag/status`
- `POST /admin/rag/config`
- `POST /admin/rag/reindex`
- `POST /admin/workshop/reset?reseed=true`

## Frontend Notes
- React app lives in `frontend/`.
- FastAPI serves built assets from `frontend/dist` under `/ui`.
- If build assets are missing, `/ui` returns `503` with an explicit error message.

## RAG RedisVL Config
- `HR_RAG_INDEX_NAME` (default: `hr-policies-rag`)
- `HR_RAG_INDEX_PREFIX` (default: `hr_policies_rag`)
- `HR_RAG_EMBEDDING_DIMS` (default: `1536` for `text-embedding-ada-002`)
- `HR_RAG_MIN_SCORE` (default: `0.25`; suppresses low-relevance retrieved chunks in prompt context and live activity)
- Rebuild chunk vectors anytime with `POST /admin/rag/reindex`.

## Validation
- Full tests in container: `docker compose exec app uv run pytest -q`
- Workshop tests in container: `docker compose exec app uv run pytest -q tests/workshop`

## Workshop Material
- Workshop guide index: `WORKSHOP.md`
- Hands-on narrative path: `hands-on-lab/part-1-introduction.md`
- Code walkthrough: `CODEBASE_GUIDE.md`
- Generate starter TODO version: `python scripts/make_starter.py --output-dir ../semantic-cache-starter`
- Generate student workshop folder (`workshop/starter`): `python scripts/make_workshop_folders.py`
