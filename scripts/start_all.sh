#!/usr/bin/env bash
# Starts the whole local stack after a reboot, in dependency order (idempotent):
# Colima -> ClearML server -> lakeFS -> clearml-agents -> monitoring (API, Prometheus, Grafana, Loki) -> Jenkins + agent -> local CI
set -uo pipefail
cd "$(dirname "$0")/.."
step() { printf "\n\033[1;36m==> %s\033[0m\n" "$*"; }
step "Colima";  docker info >/dev/null 2>&1 || colima start; colima ssh -- sudo sysctl -qw vm.max_map_count=262144 || true
step "ClearML server";  ./scripts/clearml/setup_server.sh | tail -1
step "lakeFS"
if ! curl -sf -o /dev/null http://127.0.0.1:8020/api/v1/healthcheck; then
  mkdir -p .lakefs/server; (./start_lakefs.sh > .lakefs/server/stdout.log 2>&1 &)
  for _ in $(seq 1 40); do curl -sf -o /dev/null http://127.0.0.1:8020/api/v1/healthcheck && break; sleep 1; done
fi
curl -sf -o /dev/null http://127.0.0.1:8020/api/v1/healthcheck && echo "lakeFS up" || echo "lakeFS FAILED (see .lakefs/server/stdout.log)"
step "clearml-agents"; ./scripts/clearml/start_agents.sh start 2>&1 | grep -v -i warn | tail -4
step "Monitoring + inference"; ./scripts/monitoring/up.sh --logs | tail -3
step "Jenkins"
docker start rvce-jenkins >/dev/null 2>&1 || ./scripts/jenkins/up.sh
for _ in $(seq 1 60); do curl -sf -o /dev/null http://127.0.0.1:8094/login && break; sleep 2; done
./scripts/jenkins/agent.sh start
step "Local CI (watcher + 8091)"; ./ci/start.sh start | tail -1
echo
echo "ClearML http://localhost:8080 | lakeFS http://127.0.0.1:8020 | API http://localhost:8060/docs"
echo "Grafana http://localhost:3005 | Prometheus http://localhost:9090 | Jenkins http://127.0.0.1:8094 | CI http://127.0.0.1:8091"
