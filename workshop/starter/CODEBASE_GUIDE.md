# Codebase Guide

This guide maps the core files to workshop concepts so students can navigate quickly.

## Runtime Architecture

- API entrypoint: `backend/app/main.py`
- Core orchestration: `backend/app/service.py`
- Semantic cache adapter: `backend/app/cache.py`
- LLM + tool calls: `backend/app/llm.py`
- RAG retriever: `backend/app/hr_retriever.py`
- React UI: `frontend/src/App.tsx`

## Semantic Cache Flow (Where to Read)

1. Request comes in via `POST /chat` or `POST /chat/stream` in `backend/app/main.py`.
2. `DemoService._run_chat` in `backend/app/service.py` performs:
   - cache lookup
   - retrieval on miss (if RAG enabled)
   - LLM generation
   - cache storage decision
3. `SemanticCacheAdapter` in `backend/app/cache.py` handles RedisVL + memory fallback.

## RedisVL References

- Getting started:
  - https://docs.redisvl.com/en/latest/user_guide/01_getting_started.html
- Search index + vector query concepts:
  - https://docs.redisvl.com/en/latest/
- Semantic caching overview:
  - https://redis.io/blog/what-is-semantic-caching/

## Student TODOs (Starter Variant)

- `SemanticCacheAdapter._init_redisvl`
- `SemanticCacheAdapter.add_programmatic_entry`
- `DemoService._writeback_after_llm_miss`

Workshop simplification:

- Students focus on cache behavior, not embedding/vectorizer internals.
- Vectorizer bootstrap is intentionally provided as helper logic in canonical code.

These are generated into `workshop/starter` by:

- `scripts/make_starter.py`
- `scripts/make_workshop_folders.py`
