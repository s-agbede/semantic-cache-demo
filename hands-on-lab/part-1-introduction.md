# Part 1: Introduction

This lab demonstrates semantic caching for an HR chatbot using FastAPI, React, RedisVL, and OpenAI-compatible model calls.

## Goal

By the end of this workshop, students should be able to:

- explain semantic cache lookup vs LLM miss behavior,
- implement core cache wiring in the starter app,
- validate latency/cost improvements from cache hits.

## Student flow (app first, then build)

1. Open the running app first and confirm LLM responses work.
2. Move to Part 3 and implement the three cache TODOs.
3. Refresh the app and confirm miss-then-hit behavior appears.

## Architecture (at a glance)

- `frontend/` (React): chat UI, metrics, controls
- `backend/` (FastAPI): `/chat`, `/admin/*`, `/metrics/*`
- RedisVL semantic cache: similarity lookup + entry storage
- RAG path (enabled by default): policy retrieval from `hr_policies.md`

## Hosted lab framing

In a hosted lab environment, students usually see:

- an app preview frame: running app at `http://<env-host>:<APP_PORT>/ui`
- an editor frame: editable project files for the same environment

When students save code, backend hot reload applies changes; they should see behavior updates after a browser refresh.

## Start the workshop environment

```bash
cp .env.example .env
# required: set your OpenAI key before starting
# OPENAI_API_KEY=... in .env
./workshop_up.sh
# optional custom app port:
APP_PORT=8010 ./workshop_up.sh
# optional custom Redis/RedisInsight host ports:
REDIS_PORT=6385 REDISINSIGHT_PORT=5545 ./workshop_up.sh
```

`./workshop_up.sh` is deterministic: it always runs `docker compose down` first, then `docker compose up --build`.

## What to verify

- `http://127.0.0.1:8000/ui` loads the chat app.
- `http://127.0.0.1:5540` loads RedisInsight.
- Health endpoint responds:

```bash
curl -s http://127.0.0.1:8000/health
```

Expected:

- JSON contains `{"status":"ok"}`.

## Common failures and quick fixes

- Symptom: app container exits after startup
  - Fix: run `docker compose logs app --tail=200` and correct missing env values in `.env`.
- Symptom: host port bind failed (`port is already allocated`)
  - Fix: pick a free host port, for example `APP_PORT=8010 ./workshop_up.sh`.
- Symptom: Redis errors in logs
  - Fix: ensure `./workshop_up.sh` completed and `redis` is healthy.

## Checkpoint

You can run the app, open the UI, and confirm backend health before coding changes.
