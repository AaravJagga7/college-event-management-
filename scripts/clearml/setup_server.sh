#!/usr/bin/env bash
# ==============================================================================
# One-time + idempotent ClearML server bring-up on Colima/Docker
#   1. ensures Colima is running with enough memory + vm.max_map_count for ES
#   2. generates API credentials into infra/clearml-server/.env (chmod 600)
#   3. starts the server and waits for the API
#   4. writes ~/clearml.conf for the SDK + agent (if it does not exist yet)
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
COMPOSE_DIR=infra/clearml-server
ENV_FILE=${COMPOSE_DIR}/.env

if ! docker info >/dev/null 2>&1; then
  command -v colima >/dev/null || { echo "Install Colima: brew install colima docker docker-compose"; exit 1; }
  colima start --cpu 4 --memory 8 --disk 60 --vm-type vz --mount-type virtiofs
fi
colima ssh -- sudo sysctl -qw vm.max_map_count=262144 2>/dev/null || true

if [ ! -f "${ENV_FILE}" ]; then
  umask 077
  echo "CLEARML_API_ACCESS_KEY=$(openssl rand -hex 10 | tr a-f A-F)" > "${ENV_FILE}"
  echo "CLEARML_API_SECRET_KEY=$(openssl rand -base64 36 | tr -d '/+=' | cut -c1-48)" >> "${ENV_FILE}"
  echo "generated ${ENV_FILE}"
fi

docker compose -f ${COMPOSE_DIR}/docker-compose.yml --env-file "${ENV_FILE}" up -d
printf "waiting for ClearML API"
for _ in $(seq 1 90); do
  curl -sf http://localhost:8008/debug.ping >/dev/null && break; printf "."; sleep 2
done; echo
curl -sf http://localhost:8008/debug.ping >/dev/null || { echo "API did not come up"; docker compose -f ${COMPOSE_DIR}/docker-compose.yml logs --tail 50 apiserver; exit 1; }

if [ ! -f "${HOME}/clearml.conf" ]; then
  set -a; . "${ENV_FILE}"; set +a
  umask 077
  cat > "${HOME}/clearml.conf" <<CONF
api {
  web_server: http://localhost:8080
  api_server: http://localhost:8008
  files_server: http://localhost:8081
  credentials {
    access_key: "${CLEARML_API_ACCESS_KEY}"
    secret_key: "${CLEARML_API_SECRET_KEY}"
  }
}
sdk {
  development { default_output_uri: "http://localhost:8081" }
}
agent {
  # reuse the project virtualenv instead of building a fresh one per task
  package_manager { type: pip }
}
CONF
  echo "wrote ~/clearml.conf"
fi
echo "ClearML UI:  http://localhost:8080"
