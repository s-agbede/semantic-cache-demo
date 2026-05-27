#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

COMPOSE_FILES=(-f docker-compose.yml -f docker-compose.dev.yml)

APP_PORT="${APP_PORT:-8000}"
REDIS_PORT="${REDIS_PORT:-6380}"
REDISINSIGHT_PORT="${REDISINSIGHT_PORT:-5540}"

export APP_PORT
export REDIS_PORT
export REDISINSIGHT_PORT

if [[ ! -f ".env" && -f ".env.example" ]]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

echo "Restarting workshop stack (down -> up, dev hot-reload enabled)..."
echo "  APP_PORT=${APP_PORT}"
echo "  REDIS_PORT=${REDIS_PORT}"
echo "  REDISINSIGHT_PORT=${REDISINSIGHT_PORT}"
docker compose "${COMPOSE_FILES[@]}" down --remove-orphans
docker compose "${COMPOSE_FILES[@]}" up -d --build --remove-orphans "$@"

echo
docker compose "${COMPOSE_FILES[@]}" ps
echo
echo "UI: http://127.0.0.1:${APP_PORT}/ui"
echo "Health: http://127.0.0.1:${APP_PORT}/health"
echo "RedisInsight: http://127.0.0.1:${REDISINSIGHT_PORT}"
