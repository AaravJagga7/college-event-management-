#!/usr/bin/env bash
# ==============================================================================
# clearml-agent workers (host mode, no Docker)
#   default  : pipeline steps            (worker id: rvce-default)
#   services : controllers / schedulers  (worker id: rvce-services, --services-mode)
#
# The agent lives in its own venv (.venv-clearml-agent) because clearml-agent's
# virtualenv dependency conflicts with mlflow in the project venv. Tasks still run
# with the project interpreter (CLEARML_AGENT_SKIP_PIP_VENV_INSTALL) and import the
# project from RVCE_PROJECT_ROOT / PYTHONPATH.
#
# Usage: scripts/clearml/start_agents.sh [start|stop|status]
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
AGENT="${ROOT}/.venv-clearml-agent/bin/clearml-agent"
LOG_DIR="${ROOT}/.clearml-agent"
mkdir -p "${LOG_DIR}"

if [ ! -x "${AGENT}" ]; then
  /usr/bin/python3 -m venv .venv-clearml-agent
  .venv-clearml-agent/bin/pip install -q "clearml-agent==4.0.17"
fi

export RVCE_PROJECT_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CLEARML_AGENT_SKIP_PIP_VENV_INSTALL="${ROOT}/.venv/bin/python"
export CLEARML_AGENT_SKIP_PYTHON_ENV_INSTALL=1
export LAKEFS_ENDPOINT="${LAKEFS_ENDPOINT:-http://127.0.0.1:8020/api/v1}"

# --detached forks and the child dies with the launching shell on macOS, so each agent
# runs in --foreground under nohup with a pid file instead.
start_one() {  # name, extra args...
  local name="$1"; shift
  local pidfile="${LOG_DIR}/${name}.pid"
  if [ -f "${pidfile}" ] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    echo "agent ${name} already running (pid $(cat "${pidfile}"))"; return
  fi
  CLEARML_WORKER_ID="rvce-${name}" nohup "${AGENT}" daemon --queue "${name}" --create-queue --foreground "$@" \
    > "${LOG_DIR}/${name}.log" 2>&1 &
  echo $! > "${pidfile}"
  echo "agent ${name} started (pid $!, log ${LOG_DIR}/${name}.log)"
}

stop_one() {
  local pidfile="${LOG_DIR}/$1.pid"
  if [ -f "${pidfile}" ] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then
    kill "$(cat "${pidfile}")" && echo "agent $1 stopped"
  fi
  rm -f "${pidfile}"
}

case "${1:-start}" in
  start)
    start_one default
    start_one services --services-mode --cpu-only
    sleep 5; "$0" status ;;
  stop)
    stop_one default; stop_one services ;;
  status)
    "${ROOT}/.venv/bin/python" - <<'PY'
from clearml.backend_api.session.client import APIClient
c = APIClient()
for w in c.workers.get_all():
    print(f"  worker {w.id:<40} queues={[q.name for q in (w.queues or [])]}")
for q in c.queues.get_all():
    print(f"  queue  {q.name:<12} pending={len(q.entries or [])}")
PY
    ;;
esac
