# Part 3: The Solution

In this part, students implement the three core functions that make the workshop flow work end-to-end.

Before starting TODOs, keep the app open in another tab at `http://127.0.0.1:8010/ui`.
You should see LLM responses working even before cache TODOs are complete.

## TODO 1: initialize RedisVL semantic cache

File:

- `backend/app/cache.py`

Function:

- `SemanticCacheAdapter._init_redisvl(self) -> None`

What to implement:

- create RedisVL semantic cache with `distance_threshold = 1 - threshold`,
- set backend status to `redisvl` and clear backend reason on success,
- raise a clear runtime error if RedisVL init fails.

Keep it simple:

- vectorizer internals are instructor-provided (already handled by helper code),
- students should focus on cache init + status behavior.

Helpful RedisVL references:

- Semantic cache setup:
  - https://docs.redisvl.com/en/latest/user_guide/01_getting_started.html
- RedisVL semantic caching concepts:
  - https://redis.io/blog/what-is-semantic-caching/

## TODO 2: add programmatic cache insert

File:

- `backend/app/cache.py`

Function:

- `SemanticCacheAdapter.add_programmatic_entry(...) -> bool`

What to implement:

- store query/response into primary semantic cache,
- use global scope and workshop admission reason,
- return `True` for inserted, `False` for duplicate.

RedisVL write reference:

- Store/check flow with semantic cache:
  - https://docs.redisvl.com/en/latest/

## TODO 3: deterministic miss writeback

File:

- `backend/app/service.py`

Function:

- `DemoService._writeback_after_llm_miss(self, req, llm_text) -> tuple[str, str]`

What to implement:

- if live writeback disabled: `("not_written", "live_writeback_disabled")`,
- otherwise write using `add_programmatic_entry`,
- return status/reason pair:
  - `("stored_to_cache", "workshop_miss_writeback")`, or
  - `("already_in_cache", "duplicate_entry")`.

## Build and run after code changes

```bash
# If the stack is not running yet:
./workshop_up.sh
```

With dev compose enabled, backend code changes reload automatically; usually a browser refresh is enough.

## What to verify

- `/admin/cache/status` returns backend mode and threshold.
- `/admin/cache/add-entry` inserts entries successfully.
- repeated chat prompt now becomes miss then hit.

## Common failures and quick fixes

- Symptom: starter app reports `Semantic cache is not initialized`
  - Fix: implement all three TODO functions; starter defaults are intentionally degraded.
- Symptom: `/admin/cache/status` does not show `backend=redisvl`
  - Fix: verify Redis is up, `USE_REDISVL=true`, and `OPENAI_API_KEY` is set in `.env`.

## Checkpoint

The app now supports deterministic workshop behavior: miss -> LLM -> writeback -> hit.
