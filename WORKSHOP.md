# HR Semantic Cache Workshop

This workshop teaches semantic caching by letting learners observe an LLM-backed HR assistant, identify where repeated questions waste time and tokens, then implement the cache path that turns paraphrased questions into reusable answers.

Use `hands-on-lab/` as the primary learner path. The running app also exposes these docs at `/workshop`.

## Audience

This lab works best for developers who already understand HTTP APIs and basic LLM application flow. No RedisVL experience is required; the workshop introduces the relevant cache and vector-search concepts in context.

## Learning Goals

By the end, learners should be able to:

- Explain the difference between exact-match caching and semantic caching.
- Trace a chat request through cache lookup, RAG retrieval, LLM generation, and cache writeback.
- Use similarity scores to reason about cache thresholds.
- Understand why location metadata matters for policy answers.
- Validate cache behavior through the UI, API responses, telemetry, and RedisInsight.

## Learner Path

Start here:

- [Part 1: Introduction](hands-on-lab/part-1-introduction.md)

Then continue in order:

- [Part 2: Understanding the Problem](hands-on-lab/part-2-understanding-the-problem.md)
- [Part 3: The Solution](hands-on-lab/part-3-the-solution.md)
- [Part 4: Testing the Demo](hands-on-lab/part-4-testing-the-demo.md)
- [Demo Queries](hands-on-lab/demo-queries.md)

Use [Codebase Guide](CODEBASE_GUIDE.md) when learners need to find a file quickly.

## Quickstart

Create `.env`, add an API key, and start the stack:

```bash
cp .env.example .env
# required: set OPENAI_API_KEY in .env
./workshop_up.sh
```

`./workshop_up.sh` is deterministic. It always runs `docker compose down` before `docker compose up --build`, which keeps repeated workshop runs predictable.

Optional custom app port:

```bash
APP_PORT=8010 ./workshop_up.sh
```

Optional custom Redis and RedisInsight host ports:

```bash
REDIS_PORT=6385 REDISINSIGHT_PORT=5545 ./workshop_up.sh
```

Open:

- App UI: `http://127.0.0.1:8000/ui`
- Workshop guide: `http://127.0.0.1:8000/workshop`
- RedisInsight: `http://127.0.0.1:5540`

## Suggested Facilitation Flow

1. Open the UI and ask a policy question such as `How many vacation days do employees get?`.
2. Ask a paraphrase such as `How many vacation days am I entitled to?`.
3. Compare source labels, latency, token counts, and cumulative savings.
4. Change the selected employee location and repeat a location-specific policy question.
5. Open RedisInsight to inspect stored cache entries and policy index data.
6. Use the admin panel to adjust the similarity threshold and observe behavior changes.
7. Move to the starter TODOs when learners are ready to implement the cache path.

## Starter Variant

The canonical repo contains a complete solution. The starter version under `workshop/starter/` replaces selected implementation points with TODOs:

- `SemanticCacheAdapter._init_redisvl`
- `SemanticCacheAdapter.add_programmatic_entry`
- `DemoService._writeback_after_llm_miss`

Regenerate the starter folder from the canonical source with:

```bash
python scripts/make_workshop_folders.py
```

Generate a standalone starter copy outside this repo with:

```bash
python scripts/make_starter.py --output-dir ../semantic-cache-starter
```

## Validation

Run workshop tests in the app container:

```bash
docker compose exec app uv run pytest -q tests/workshop
```

Run the full backend suite locally:

```bash
uv run --extra dev pytest -q
```

Learners should also validate through the UI using the sequence in [Part 4: Testing the Demo](hands-on-lab/part-4-testing-the-demo.md).
