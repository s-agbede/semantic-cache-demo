# Codebase Guide

This guide maps the main files to the concepts learners encounter in the HR semantic cache workshop.

## Big Picture

The app is intentionally small:

- FastAPI owns the API, workshop docs, static UI hosting, and admin endpoints.
- `DemoService` owns the request workflow and telemetry decisions.
- RedisVL provides semantic cache lookup and policy-vector search when available.
- A memory fallback keeps tests and local development usable when RedisVL is unavailable.
- React provides a single-page UI for chat, live activity, metrics, and admin controls.

## Runtime Map

| Concept | File |
| --- | --- |
| API entrypoint and routes | `backend/app/main.py` |
| Chat orchestration | `backend/app/service.py` |
| Semantic cache adapter | `backend/app/cache.py` |
| LLM calls and tool schema | `backend/app/llm.py` |
| HR policy retrieval | `backend/app/hr_retriever.py` |
| Request and response models | `backend/app/models.py` |
| Cost estimates | `backend/app/costing.py` |
| Telemetry aggregation | `backend/app/telemetry.py` |
| Curated FAQ seed data | `sample_faqs.py` |
| RAG source document | `hr_policies.md` |
| React application | `frontend/src/App.tsx` |

## Request Flow

1. `POST /chat` or `POST /chat/stream` enters through `backend/app/main.py`.
2. The route hands the request to `DemoService` in `backend/app/service.py`.
3. `DemoService` normalizes metadata such as location and cache scope.
4. The service asks `SemanticCacheAdapter` in `backend/app/cache.py` for a semantic match.
5. On a cache hit, the service returns the cached answer and records avoided cost.
6. On a cache miss, the service retrieves relevant HR policy chunks through `backend/app/hr_retriever.py`.
7. The LLM client in `backend/app/llm.py` generates a grounded answer.
8. The service applies writeback rules and may store the answer in the semantic cache.
9. The response returns with metadata that the UI uses to show source, timing, tokens, and live activity.

## Cache Path

Read these methods first when studying semantic caching:

- `DemoService._run_chat`
- `DemoService._writeback_after_llm_miss`
- `SemanticCacheAdapter.lookup`
- `SemanticCacheAdapter.add_programmatic_entry`
- `SemanticCacheAdapter.entries`

The canonical implementation supports RedisVL plus a memory fallback. The starter variant keeps the same shape but stubs selected methods so learners can complete the cache path.

## RAG Path

Read these files when studying retrieval:

- `hr_policies.md`: the source document.
- `backend/app/hr_retriever.py`: chunking, indexing, retrieval, and fallback scoring.
- `DemoService._format_retrieved_policy_context`: prompt context formatting.
- `DemoService._select_chunks_for_location`: location-aware chunk selection.

RAG is enabled by default through `ENABLE_HR_RAG=true`. Rebuild the policy index with:

```bash
curl -X POST http://127.0.0.1:8000/admin/rag/reindex
```

## UI Map

Most UI behavior is in `frontend/src/App.tsx`.

The UI includes:

- Employee slot selection with location metadata.
- Chat composer and response timeline.
- Live activity events from `POST /chat/stream`.
- Metrics panels for latency, cost, tokens, hits, and misses.
- Cache controls for threshold, seed data, entries, and live writeback.
- RAG controls for status, configuration, and reindexing.
- Similarity checker for comparing two phrases before sending a chat prompt.

The small components in `frontend/src/components/ui/` are local primitives used by the app.

## Workshop TODOs

The starter variant asks learners to focus on three implementation points:

- `SemanticCacheAdapter._init_redisvl`
- `SemanticCacheAdapter.add_programmatic_entry`
- `DemoService._writeback_after_llm_miss`

This keeps the lab centered on cache behavior rather than every embedding and vectorizer detail. The completed repo includes helper logic for vectorizer setup, retrieval fallback, and UI instrumentation.

## Useful Commands

Run the full stack:

```bash
./workshop_up.sh
```

Run backend tests:

```bash
uv run --extra dev pytest -q
```

Run workshop tests inside the container:

```bash
docker compose exec app uv run pytest -q tests/workshop
```

Build the frontend:

```bash
cd frontend
npm run build
```

## RedisVL References

- Getting started: https://docs.redisvl.com/en/latest/user_guide/01_getting_started.html
- RedisVL documentation: https://docs.redisvl.com/en/latest/
- Semantic caching overview: https://redis.io/blog/what-is-semantic-caching/
