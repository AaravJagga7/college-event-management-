#!/usr/bin/env bash
# ==============================================================================
# Dagster Webserver + Daemon (sensors & schedules) Launcher
# ==============================================================================
# Uses a persistent DAGSTER_HOME (.dagster_home/) so run history, asset
# materializations and sensor cursors survive restarts. `dagster dev` starts the
# webserver AND the daemon, which the retraining sensor and monitoring schedule need.
# ==============================================================================
set -e

PORT=${1:-3000}
HOST="127.0.0.1"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

export DAGSTER_HOME="${DAGSTER_HOME:-${PROJECT_DIR}/.dagster_home}"
mkdir -p "${DAGSTER_HOME}"
[ -f "${DAGSTER_HOME}/dagster.yaml" ] || cat > "${DAGSTER_HOME}/dagster.yaml" <<'EOF'
telemetry:
  enabled: false
EOF

echo "================================================================================"
echo "🚀 Starting Dagster webserver + daemon (lakeFS, Aim, Evidently)"
echo "================================================================================"
echo "📍 Code Location: dagster_orchestration.definitions"
echo "🗂  DAGSTER_HOME:  ${DAGSTER_HOME}"
echo "🌐 UI URL:        http://${HOST}:${PORT}"
echo "================================================================================"

cd "${PROJECT_DIR}"
exec .venv/bin/dagster dev \
  -m dagster_orchestration \
  -h "${HOST}" \
  -p "${PORT}"
