# Part 4: Testing the Demo

At this point, the goal is to run repeatable validation checks and confirm semantic cache behavior is correct.

Starter behavior reminder:
- Before TODO completion, the app should still answer from LLM.
- Cache hits should become reliable only after Part 3 TODOs are implemented.

## 1. Verify workshop cache setup

```bash
curl -s -X POST http://127.0.0.1:8000/admin/cache/init \
  -H 'Content-Type: application/json' \
  -d '{"similarity_threshold":0.70,"enable_live_writeback":true}'

curl -s http://127.0.0.1:8000/admin/cache/status
```

What to verify:

- threshold is `0.70`,
- backend is `redisvl`.

## 2. Validate miss -> writeback -> semantic hit

```bash
curl -s -X POST http://127.0.0.1:8000/admin/workshop/reset?reseed=false

curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"How many vacation days do employees get?","user_id":"student-1","session_id":"lab-1","cache_enabled":true,"cache_scope":"global"}'

curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"How many vacation days are employees entitled to?","user_id":"student-1","session_id":"lab-1","cache_enabled":true,"cache_scope":"global"}'
```

What to verify:

- first source is `llm`,
- second source is often `cache` when similarity is above threshold,
- second response latency is typically lower.

## 3. Test threshold behavior with paraphrases

```bash
curl -s -X POST http://127.0.0.1:8000/admin/cache-threshold \
  -H 'Content-Type: application/json' \
  -d '{"similarity_threshold":0.92}'

curl -s -X POST http://127.0.0.1:8000/admin/cache-threshold \
  -H 'Content-Type: application/json' \
  -d '{"similarity_threshold":0.70}'
```

What to verify:

- stricter threshold reduces paraphrase hit probability,
- relaxed threshold increases paraphrase reuse.

## 4. Test programmatic insert endpoint

```bash
curl -s -X POST http://127.0.0.1:8000/admin/cache/add-entry \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is PTO?","response":"PTO means paid time off.","ttl_seconds":3600}'

curl -s -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What is PTO?","user_id":"student-1","session_id":"lab-2","cache_enabled":true,"cache_scope":"global"}'
```

What to verify:

- add-entry result is `inserted` on first call,
- `What is PTO?` is served from cache.

## 5. Run workshop tests

```bash
docker compose exec app uv run pytest -q tests/workshop
```

What to verify:

- completed implementation: tests pass,
- student starter before TODO completion: workshop tests fail on TODO-related assertions.

## 6. Validate in the UI (recommended for students)

Open:

- `http://127.0.0.1:8000/ui`

Then run this sequence in chat:

1. Ask: `How many vacation days do employees get?`
2. Ask a similar query: `How many vacation days am I entitled to?`
3. Open response details and compare:
   - source (typically `From LLM` then `From Cache`)
   - latency
   - cost/tokens
4. Try a paraphrase and adjust threshold in controls to observe hit/miss changes.

What to verify:

- students can reproduce API behavior directly in the UI,
- cache behavior is visible without using curl.

## Common failures and quick fixes

- Symptom: compose started but app cannot connect to Redis
  - Fix: confirm Redis is running and `REDIS_URL` is correct.
- Symptom: chat or cache init returns `No LLM provider is configured` or `OPENAI_API_KEY is required`
  - Fix: set `OPENAI_API_KEY` in `.env` and restart with `./workshop_up.sh`.
- Symptom: tests fail in starter
  - Fix: this is expected until TODOs are implemented.

## Checkpoint

You have validated the complete workshop flow and can now run the demo confidently.
