#!/usr/bin/env bash
# Starts the Jenkins controller (Docker/Colima) and connects the macOS host agent.
#   UI: http://127.0.0.1:8094   (user admin, password in infra/jenkins/.env)
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"; DIR=infra/jenkins; ENV="${DIR}/.env"
docker info >/dev/null 2>&1 || colima start
if [ ! -f "${ENV}" ]; then
  umask 077
  {
    echo "JENKINS_ADMIN_PASSWORD=$(openssl rand -base64 18 | tr -d '/+=')"
    echo "RVCE_PROJECT_ROOT=\"${ROOT}\""
    echo "AGENT_WORKDIR=\"${HOME}/.jenkins-agent\""
  } > "${ENV}"
  echo "generated ${ENV}"
fi
docker compose -f ${DIR}/docker-compose.yml up -d --build
printf "waiting for Jenkins"
for _ in $(seq 1 90); do
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8094/login || true)
  [ "${code}" = "200" ] && break; printf "."; sleep 2
done; echo
"$(dirname "$0")/agent.sh" start
echo "Jenkins: http://127.0.0.1:8094  (user admin, password: grep JENKINS_ADMIN_PASSWORD ${ENV})"
