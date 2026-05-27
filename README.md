# HR Semantic Cache Demo

A workshop-ready HR assistant that shows how semantic caching changes the behavior, cost, and latency of an LLM-backed application.

The app combines a FastAPI backend, a React UI served from `/ui`, OpenAI model calls, RedisVL semantic caching, and Redis-backed retrieval over a small HR policy handbook. It is designed for live demos and hands-on labs where students can see the difference between cache misses, semantic cache hits, and RAG-grounded answers.

## What You Can Show

- A chat experience for common HR policy questions.
- Semantic cache hits across paraphrased questions, not just exact repeats.
- Location-aware cache behavior for EMEA, APAC, and LATAM policy answers.
- RAG retrieval from `hr_policies.md` when no cache entry is available.
- Live activity events that show cache lookup, retrieval, LLM generation, and writeback decisions.
- Session and cumulative metrics for latency, token usage, cost, and cache savings.
- Admin controls for cache entries, similarity checks, thresholds, live writeback, and RAG reindexing.

## Quickstart

1. Create the environment file:

   ```bash
   cp .env.example .env
   ```

2. Add your OpenAI API key to `.env`:

   ```bash
   OPENAI_API_KEY=...
   ```

3. Start the full stack:

   ```bash
   ./workshop_up.sh
   ```

   The script always runs `docker compose down` first, then rebuilds and starts the stack with `docker compose up --build`.

4. Open the demo:

   - App UI: `http://127.0.0.1:8000/ui`
   - Workshop guide: `http://127.0.0.1:8000/workshop`
   - RedisInsight: `http://127.0.0.1:5540`

To use a different app port:

```bash
APP_PORT=8010 ./workshop_up.sh
```

To use different Redis or RedisInsight host ports:

```bash
REDIS_PORT=6385 REDISINSIGHT_PORT=5545 ./workshop_up.sh
```

## Development Loop

For workshop facilitation, start the stack once and edit backend files in place:

```bash
./workshop_up.sh
```

Then edit files under `backend/` and refresh the browser. The backend runs with uvicorn reload enabled in the development compose file.

The React app lives in `frontend/`. FastAPI serves production assets from `frontend/dist` under `/ui`. If the built assets are missing, `/ui` returns a clear `503` message.

## Runtime Flow

On startup, the backend seeds curated FAQ entries into the semantic cache and builds the HR policy retrieval index when RAG is enabled.

For each chat request:

1. Normalize request metadata, including user location.
2. Look for a semantic cache match.
3. If there is a cache hit, return the cached answer and record savings.
4. If there is a miss, retrieve relevant policy chunks from `hr_policies.md`.
5. Ask the LLM for a grounded answer using the retrieved policy context.
6. Apply the writeback policy and optionally store the answer for future semantic matches.
7. Return response metadata and telemetry to the UI.

RAG is enabled by default with `ENABLE_HR_RAG=true`.

## Important Configuration

The main settings are defined in `.env.example`.

- `OPENAI_API_KEY`: required for live LLM calls and RedisVL vectorization.
- `OPENAI_MODEL`: chat model used by the assistant.
- `EMBEDDING_MODEL`: embedding model used by RedisVL.
- `REDIS_URL`: Redis connection string.
- `REDISVL_CACHE_NAME`: semantic cache name.
- `CACHE_SIMILARITY_THRESHOLD`: minimum score for cache matches.
- `USE_REDISVL`: enables RedisVL cache behavior when available.
- `ENABLE_HR_RAG`: enables policy retrieval from `hr_policies.md`.
- `HR_POLICIES_PATH`: source Markdown file for RAG.
- `HR_RAG_TOP_K`: number of retrieved chunks to consider.
- `HR_RAG_MIN_SCORE`: minimum relevance score shown in prompt context and live activity.
- `HR_RAG_INDEX_NAME`: RedisVL search index for HR policy chunks.
- `HR_RAG_INDEX_PREFIX`: Redis key prefix for HR policy chunks.
- `HR_RAG_EMBEDDING_DIMS`: embedding dimension count.

## API Surface

Chat:

- `POST /chat`
- `POST /chat/stream`
- `POST /session/new`

Metrics and exports:

- `GET /metrics/session/{session_id}`
- `GET /metrics/cumulative`
- `GET /export`

Workshop and UI:

- `GET /ui`
- `GET /workshop`
- `GET /workshop/{doc_id}`

Cache admin:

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

RAG and workshop admin:

- `GET /admin/rag/status`
- `POST /admin/rag/config`
- `POST /admin/rag/reindex`
- `GET /admin/hr-policies`
- `POST /admin/workshop/reset?reseed=true`

## Validation

Run the backend tests:

```bash
uv run --extra dev pytest -q
```

Run the workshop-focused tests inside the container:

```bash
docker compose exec app uv run pytest -q tests/workshop
```

Build the frontend:

```bash
cd frontend
npm run build
```

## Workshop Material

- `WORKSHOP.md`: facilitator and learner entry point.
- `hands-on-lab/`: guided student narrative.
- `hands-on-lab/demo-queries.md`: prompts for live demos and validation.
- `CODEBASE_GUIDE.md`: source map for the main backend and frontend files.
- `hr_policies.md`: policy source used by the RAG retriever.
- `workshop/starter/`: generated starter version with TODOs.

To regenerate a standalone starter repo:

```bash
python scripts/make_starter.py --output-dir ../semantic-cache-starter
```

To regenerate the checked-in workshop starter folder:

```bash
python scripts/make_workshop_folders.py
```
