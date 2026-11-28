#!/usr/bin/env bash
# Aim UI (http://127.0.0.1:43800) from its own venv (Aim's UI needs SQLAlchemy 2, the project venv has 1.4 for Dagster).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv-aim/bin/aim ] || { /usr/bin/python3 -m venv .venv-aim && .venv-aim/bin/pip install -q "aim==3.29.1"; }
for p in $(lsof -tiTCP:43800 -sTCP:LISTEN 2>/dev/null); do kill "$p"; done   # includes uvicorn workers
sleep 1
nohup .venv-aim/bin/aim up --repo . --host 127.0.0.1 --port 43800 > .aim-ui.log 2>&1 &
echo "Aim UI: http://127.0.0.1:43800"
