#!/usr/bin/env bash
# Permanent Jenkins agent "mac-host" on this Mac (inbound, WebSocket). Builds use the project venv.
# Usage: scripts/jenkins/agent.sh [start|stop|status]
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"; set -a; . infra/jenkins/.env; set +a
JAVA="${JAVA_HOME:-/opt/homebrew/opt/openjdk@21}/bin/java"
URL=http://127.0.0.1:8094
mkdir -p "${AGENT_WORKDIR}"; PID="${AGENT_WORKDIR}/agent.pid"
case "${1:-start}" in
  start)
    if [ -f "${PID}" ] && kill -0 "$(cat "${PID}")" 2>/dev/null; then echo "agent already running"; exit 0; fi
    curl -sf -o "${AGENT_WORKDIR}/agent.jar" "${URL}/jnlpJars/agent.jar"
    SECRET=$(curl -sf -u "admin:${JENKINS_ADMIN_PASSWORD}" "${URL}/computer/mac-host/jenkins-agent.jnlp" \
             | sed -n 's:.*<application-desc><argument>\([a-f0-9]*\)</argument>.*:\1:p')
    [ -n "${SECRET}" ] || { echo "could not read agent secret"; exit 1; }
    # PATH for builds: Homebrew (docker, git) + system tools
    PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" nohup "${JAVA}" -jar "${AGENT_WORKDIR}/agent.jar" \
      -url "${URL}" -name mac-host -secret "${SECRET}" -webSocket -workDir "${AGENT_WORKDIR}" \
      > "${AGENT_WORKDIR}/agent.log" 2>&1 &
    echo $! > "${PID}"; echo "agent started (pid $!, log ${AGENT_WORKDIR}/agent.log)" ;;
  stop)
    [ -f "${PID}" ] && kill "$(cat "${PID}")" 2>/dev/null && echo "agent stopped"; rm -f "${PID}" ;;
  status)
    curl -s -u "admin:${JENKINS_ADMIN_PASSWORD}" "${URL}/computer/mac-host/api/json?tree=offline,idle" ; echo ;;
esac
