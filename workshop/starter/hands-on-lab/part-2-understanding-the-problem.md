# Part 2: Understanding the Problem

Without semantic caching, repeated or similar questions repeatedly call the LLM, increasing latency and token cost.

## Why semantic cache matters

The runtime flow should be:

1. Check semantic cache for similar prior question.
2. On cache hit, serve cached answer quickly.
3. On miss, call LLM and write response back for future reuse.

## Baseline: observe miss then semantic hit

Starter note:
- If you are using `workshop/starter`, this section may return explicit TODO errors until you complete **Part 3 (TODO 1)**.
- Read this part for concepts, then implement Part 3, then come back and run these commands.

Use a clean session and initialize cache settings:

```bash
curl -s -X POST http://127.0.0.1:8010/admin/workshop/reset?reseed=false
curl -s -X POST http://127.0.0.1:8010/admin/cache/init \
  -H 'Content-Type: application/json' \
  -d '{"similarity_threshold":0.70,"enable_live_writeback":true}'
```

Run a prompt and then a close paraphrase:

```bash
curl -s -X POST http://127.0.0.1:8010/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"How many vacation days do employees get?","user_id":"student-1","session_id":"lab-1","cache_enabled":true,"cache_scope":"global"}'

curl -s -X POST http://127.0.0.1:8010/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"How many vacation days are employees entitled to?","user_id":"student-1","session_id":"lab-1","cache_enabled":true,"cache_scope":"global"}'
```

## What to verify

- First response source is `llm`.
- Second response source is often `cache` (if similarity exceeds threshold).
- Second latency is lower than first in most runs.

Optional similarity check before running:

```bash
curl -s -X POST http://127.0.0.1:8010/admin/cache/similarity \
  -H 'Content-Type: application/json' \
  -d '{"phrase_a":"How many vacation days do employees get?","phrase_b":"How many vacation days are employees entitled to?"}'
```

Check cumulative metrics:

```bash
curl -s http://127.0.0.1:8010/metrics/cumulative
```

Expected trend:

- `request_count` increases by 2.
- `cache_served_count` increases by at least 1.

## Threshold tradeoff (precision vs recall)

Set strict threshold:

```bash
curl -s -X POST http://127.0.0.1:8010/admin/cache-threshold \
  -H 'Content-Type: application/json' \
  -d '{"similarity_threshold":0.92}'
```

Set relaxed threshold:

```bash
curl -s -X POST http://127.0.0.1:8010/admin/cache-threshold \
  -H 'Content-Type: application/json' \
  -d '{"similarity_threshold":0.70}'
```

## Common failures and quick fixes

- Symptom: paraphrase query returns `llm` instead of `cache`
  - Fix: lower threshold or use a closer paraphrase pair with higher similarity.
- Symptom: similarity behavior seems inconsistent
  - Fix: compare phrases with `/admin/cache/similarity` and keep threshold aligned.

## Checkpoint

You can explain and demonstrate miss vs hit behavior and threshold impact.
