#!/usr/bin/env bash
# Local CI: Jenkins-style UI (http://127.0.0.1:8091) + file watcher + git post-commit hook.
# Usage: ci/start.sh [start|stop|status]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"; RUN="${ROOT}/ci/builds"; mkdir -p "${RUN}"
HOOK="${ROOT}/.git/hooks/post-commit"
case "${1:-start}" in
  start)
    if [ ! -f "${HOOK}" ] || ! grep -q "jenkins/trigger.sh" "${HOOK}"; then
      cat > "${HOOK}" <<'HOOKEOF'
#!/usr/bin/env bash
# Local CI: build every commit in the background (see ci/runner.py)
cd "$(git rev-parse --show-toplevel)" || exit 0
[ -x scripts/jenkins/trigger.sh ] && scripts/jenkins/trigger.sh commit >> ci/builds/hook.out 2>&1 &
nohup .venv/bin/python -m ci.runner --trigger commit >> ci/builds/hook.out 2>&1 &
HOOKEOF
      chmod +x "${HOOK}"; echo "installed git post-commit hook"
    fi
    for svc in server watcher; do
      pid="${RUN}/${svc}.pid"
      if [ -f "${pid}" ] && kill -0 "$(cat "${pid}")" 2>/dev/null; then echo "${svc} already running"; continue; fi
      if [ "${svc}" = server ]; then
        nohup .venv/bin/uvicorn ci.server:app --host 127.0.0.1 --port 8091 > "${RUN}/server.out" 2>&1 &
      else
        nohup .venv/bin/python -u -m ci.runner --watch > "${RUN}/watcher.out" 2>&1 &
      fi
      echo $! > "${pid}"; echo "${svc} started (pid $!)"
    done
    echo "Jenkins-style CI: http://127.0.0.1:8091" ;;
  stop)
    for svc in server watcher; do pid="${RUN}/${svc}.pid"; [ -f "${pid}" ] && kill "$(cat "${pid}")" 2>/dev/null && echo "${svc} stopped"; rm -f "${pid}"; done ;;
  status)
    for svc in server watcher; do pid="${RUN}/${svc}.pid"; if [ -f "${pid}" ] && kill -0 "$(cat "${pid}")" 2>/dev/null; then echo "${svc}: running"; else echo "${svc}: stopped"; fi; done ;;
esac
