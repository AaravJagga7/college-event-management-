#!/usr/bin/env bash
# Evidently UI (http://127.0.0.1:8085) + Evidently Model Drift page with retrain buttons (http://127.0.0.1:8097)
set -euo pipefail
cd "$(dirname "$0")/.."
for p in 8085 8097; do for pid in $(lsof -tiTCP:$p -sTCP:LISTEN 2>/dev/null); do kill "$pid"; done; done
sleep 1
nohup .venv/bin/evidently ui --workspace evidently_workspace --host 127.0.0.1 --port 8085 > .evidently-ui.log 2>&1 &
nohup .venv/bin/uvicorn monitoring_ui.server:app --host 127.0.0.1 --port 8097 > .model-drift-ui.log 2>&1 &
echo "Evidently UI:      http://127.0.0.1:8085"
echo "Model drift page:  http://127.0.0.1:8097"
