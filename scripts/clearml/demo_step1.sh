#!/usr/bin/env bash
# ==============================================================================
# Step 1 demo: ClearML pipeline on lakeFS data, model registry, champion gate
# ==============================================================================
# 1. ClearML server (Colima/Docker)   2. lakeFS server   3. clearml-agent workers
# 4. pipeline run #1 (steps on agents) 5. registry state  6. pipeline run #2 -> gate keeps challengers in staging
# Pass --local to run steps as local subprocesses instead of on agents.
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE_FLAG="${1:-}"
PY=.venv/bin/python
step() { printf "\n\033[1;36m==> %s\033[0m\n" "$*"; }

step "1/6 ClearML server"
./scripts/clearml/setup_server.sh | tail -1

step "2/6 lakeFS server"
if ! curl -sf http://127.0.0.1:8020/api/v1/healthcheck >/dev/null; then
  (./start_lakefs.sh > .lakefs/server/stdout.log 2>&1 &) ; sleep 8
fi
$PY - <<'PY'
from mlops_clearml.lakefs_io import make_client, resolve_ref
print("lakeFS main ->", resolve_ref(make_client(), "college-event-data", "main")["commit_id"][:12])
PY

if [ "${MODE_FLAG}" != "--local" ]; then
  step "3/6 clearml-agent workers"
  ./scripts/clearml/start_agents.sh start
else
  step "3/6 (local mode: no agents)"
fi

step "4/6 Pipeline run #1"
$PY -m mlops_clearml.pipeline ${MODE_FLAG} > .clearml-agent/demo_run1.log 2>&1
$PY -m mlops_clearml.approve last-run

step "5/6 Model registry (production / staging / lakeFS tags)"
$PY -m mlops_clearml.approve list

step "6/6 Pipeline run #2 on the same commit -> champion gate"
$PY -m mlops_clearml.pipeline ${MODE_FLAG} > .clearml-agent/demo_run2.log 2>&1
$PY -m mlops_clearml.approve last-run

echo
echo "ClearML UI:  http://localhost:8080   (project 'RVCE Event Intelligence' -> Pipelines / Models)"
echo "lakeFS UI:   http://127.0.0.1:8020"
echo "Approve a staging model:  $PY -m mlops_clearml.approve approve <model_id> --approver <you> --reason '<why>'"
