# HR Semantic Cache Workshop

Use the `hands-on-lab/` folder as the primary student path.

## Learner Entry Point

Start here:

- [Part 1: Introduction](hands-on-lab/part-1-introduction.md)

Then continue in order:

- [Part 2: Understanding the Problem](hands-on-lab/part-2-understanding-the-problem.md)
- [Part 3: The Solution](hands-on-lab/part-3-the-solution.md)
- [Part 4: Testing the Demo](hands-on-lab/part-4-testing-the-demo.md)
- [Demo Queries](hands-on-lab/demo-queries.md)

## Quickstart

```bash
cp .env.example .env
# required: set OPENAI_API_KEY in .env
./workshop_up.sh
# optional custom app port:
APP_PORT=8010 ./workshop_up.sh
# optional custom Redis/RedisInsight host ports:
REDIS_PORT=6385 REDISINSIGHT_PORT=5545 ./workshop_up.sh
```

`./workshop_up.sh` is deterministic: it always runs `docker compose down` first, then `docker compose up --build`.

Open:

- App UI: `http://127.0.0.1:8000/ui`
- RedisInsight: `http://127.0.0.1:5540`

## Validation Commands

```bash
docker compose exec app uv run pytest -q tests/workshop
```

Students should also validate through the UI at `http://127.0.0.1:8000/ui` using the sequence in `hands-on-lab/part-4-testing-the-demo.md`.
