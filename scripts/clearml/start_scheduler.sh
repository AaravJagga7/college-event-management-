#!/usr/bin/env bash
# Starts/stops the ClearML schedulers (one process each; ClearML allows one task per process).
#   tasks    : weekly retrain (Sun 02:00 UTC) + launch on new lakeFS commits (every 15 min)
#   triggers : on model tagged `approved` -> promote if pending-approval and still better
# Usage: scripts/clearml/start_scheduler.sh [start|stop|status]
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"; LOG_DIR="${ROOT}/.clearml-agent"; mkdir -p "${LOG_DIR}"
export RVCE_PROJECT_ROOT="${ROOT}" LAKEFS_ENDPOINT="${LAKEFS_ENDPOINT:-http://127.0.0.1:8020/api/v1}"
for mode in tasks triggers; do
  pidfile="${LOG_DIR}/scheduler-${mode}.pid"
  case "${1:-start}" in
    start)
      if [ -f "${pidfile}" ] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then echo "scheduler ${mode} already running"; continue; fi
      nohup "${ROOT}/.venv/bin/python" -m mlops_clearml.scheduler --mode "${mode}" > "${LOG_DIR}/scheduler-${mode}.log" 2>&1 &
      echo $! > "${pidfile}"; echo "scheduler ${mode} started (pid $!)" ;;
    stop)
      [ -f "${pidfile}" ] && kill "$(cat "${pidfile}")" 2>/dev/null && echo "scheduler ${mode} stopped"; rm -f "${pidfile}" ;;
    status)
      if [ -f "${pidfile}" ] && kill -0 "$(cat "${pidfile}")" 2>/dev/null; then echo "scheduler ${mode}: running"; else echo "scheduler ${mode}: stopped"; fi ;;
  esac
done
