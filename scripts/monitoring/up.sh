#!/usr/bin/env bash
# Builds and starts inference + Prometheus + Grafana (+ Loki/Promtail with --logs) on Colima/Docker.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"; DIR=infra/monitoring; ENV="${DIR}/.env"
docker info >/dev/null 2>&1 || colima start
docker network inspect clearml_frontend >/dev/null 2>&1 || { echo "ClearML server not running: scripts/clearml/setup_server.sh"; exit 1; }
[ -f .env.inference ] || { umask 077; echo "INFERENCE_API_KEYS=[\"$(openssl rand -hex 24)\"]" > .env.inference; }
if [ ! -f "${ENV}" ]; then
  umask 077
  grep -E "^CLEARML_API_(ACCESS|SECRET)_KEY=" infra/clearml-server/.env > "${ENV}"
  echo "GRAFANA_ADMIN_PASSWORD=$(openssl rand -base64 18 | tr -d '/+=')" >> "${ENV}"
fi
mkdir -p model_cache reports/serving
# a host-run uvicorn on 8060 (development) would block the container port
pid=$(lsof -tiTCP:8060 -sTCP:LISTEN 2>/dev/null || true)
if [ -n "${pid}" ] && ps -p "${pid}" -o command= | grep -q "inference_service.main:app"; then kill "${pid}"; sleep 1; fi
PROFILE=(); [ "${1:-}" = "--logs" ] && PROFILE=(--profile logs)
docker compose -f ${DIR}/docker-compose.yml --env-file "${ENV}" ${PROFILE[@]+"${PROFILE[@]}"} up -d --build
for _ in $(seq 1 60); do curl -sf http://127.0.0.1:8060/ready >/dev/null && break; sleep 2; done
curl -s http://127.0.0.1:8060/ready; echo
echo "Grafana:    http://localhost:3005  (user admin, password in ${ENV})"
echo "Prometheus: http://localhost:9090   Inference: http://localhost:8060/docs"
