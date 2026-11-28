"""
Automation for the training pipeline.

TaskScheduler
  * daily-retrain-check  daily at retraining.schedule (UTC): mlops_clearml.retrain_trigger
                         (drift + rolling MAE + new lakeFS rows, minimum samples, cooldown; every
                         decision logged as a ClearML task; on retrain: lakeFS branch + challenger pipeline)
  check_lakefs_and_launch (launch on every new lakeFS commit) is kept for manual/cron use only:
  scheduled retraining goes through the cooldown-protected trigger.
TriggerScheduler
  * on-approved        when a model gets the `approved` tag (CLI or ClearML UI): promote it if it
                       passed the champion-vs-challenger comparison, archive the old champion, /reload API

ClearML allows one task per process, so each scheduler runs as its own process:
      python -m mlops_clearml.scheduler --mode tasks      (cron + lakeFS poller)
      python -m mlops_clearml.scheduler --mode triggers   (approval trigger)
      python -m mlops_clearml.scheduler --once            (single lakeFS check, for cron/testing)
  scripts/clearml/start_scheduler.sh starts/stops both.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from mlops_clearml.config import PROJECT_ROOT, clean_subprocess_env, load_config

STATE_FILE = os.path.join(PROJECT_ROOT, ".clearml-agent", "scheduler_state.json")


def _read_state(path: str = STATE_FILE) -> Dict[str, Any]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write_state(state: Dict[str, Any], path: str = STATE_FILE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


def launch_pipeline(lakefs_ref: str, reason: str, runner: Optional[Callable] = None) -> int:
    """Start the pipeline (controller in a subprocess, steps on the clearml-agent 'default' queue)."""
    cmd = [sys.executable, "-m", "mlops_clearml.pipeline", "--ref", lakefs_ref]
    env = clean_subprocess_env(RVCE_PROJECT_ROOT=PROJECT_ROOT, RVCE_PIPELINE_TRIGGER=reason)
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] launching pipeline on {lakefs_ref}: {reason}")
    return (runner or subprocess.call)(cmd, cwd=PROJECT_ROOT, env=env)


def check_lakefs_and_launch(client: Any = None, cfg: Optional[Dict[str, Any]] = None, state_path: str = STATE_FILE,
                            runner: Optional[Callable] = None) -> Dict[str, Any]:
    """Launch the pipeline when the lakeFS branch has a new commit (each commit trains once)."""
    from mlops_clearml import lakefs_io
    cfg = cfg or load_config()
    lk = cfg["lakefs"]
    client = client or lakefs_io.make_client()
    head = lakefs_io.resolve_ref(client, lk["repository"], lk["ref"])["commit_id"]
    state = _read_state(state_path)
    last = state.get("last_trained_commit")
    if head == last:
        return {"launched": False, "commit": head, "reason": "no new lakeFS commit"}
    if last is None:  # first run: remember the current head instead of retraining on old data
        state["last_trained_commit"] = head
        _write_state(state, state_path)
        return {"launched": False, "commit": head, "reason": "baseline recorded"}
    rc = launch_pipeline(head, f"new lakeFS commit {head[:12]} on {lk['ref']}", runner)
    if rc == 0:
        state.update(last_trained_commit=head, last_launch=datetime.now(timezone.utc).isoformat())
        _write_state(state, state_path)
    return {"launched": True, "commit": head, "exit_code": rc}


def weekly_retrain() -> None:
    launch_pipeline(load_config()["lakefs"]["ref"], "weekly scheduled retrain")


def on_model_approved(model_id: str) -> None:
    """TriggerScheduler callback: promote an approved, pending model if it still beats the champion."""
    from mlops_clearml.approve import promote_if_approved
    print(promote_if_approved(model_id))


def daily_retrain_check() -> None:
    """Daily: drift + rolling MAE + new data -> cooldown -> (branch + challenger pipeline). Logged in ClearML."""
    subprocess.call([sys.executable, "-m", "mlops_clearml.retrain_trigger"], cwd=PROJECT_ROOT,
                    env=clean_subprocess_env(RVCE_PROJECT_ROOT=PROJECT_ROOT))


def build_task_scheduler(cfg: Optional[Dict[str, Any]] = None, poll_minutes: int = 15):
    """Daily retraining check at retraining.schedule (UTC). Each check runs in a subprocess so it gets its
    own ClearML task (`retrain-trigger-decision`)."""
    from clearml.automation import TaskScheduler
    cfg = cfg or load_config()
    project = cfg["clearml"]["project"]
    when = cfg["retraining"]["schedule"]
    tasks = TaskScheduler(sync_frequency_minutes=1, force_create_task_name="rvce-training-scheduler",
                          force_create_task_project=project)
    tasks.add_task(schedule_function=daily_retrain_check, name="daily-retrain-check", hour=when["hour"],
                   minute=when["minute"], recurring=True, single_instance=True)
    return tasks


def build_trigger_scheduler(cfg: Optional[Dict[str, Any]] = None):
    from clearml.automation import TriggerScheduler
    cfg = cfg or load_config()
    project = cfg["clearml"]["project"]
    triggers = TriggerScheduler(pooling_frequency_minutes=1, force_create_task_name="rvce-approval-trigger",
                                force_create_task_project=project)
    triggers.add_model_trigger(schedule_function=on_model_approved, name="on-approved", trigger_project=project,
                               trigger_on_tags=["approved"])
    return triggers


def main(argv=None):
    p = argparse.ArgumentParser(description="RVCE pipeline scheduler")
    p.add_argument("--mode", choices=["tasks", "triggers"], default="tasks")
    p.add_argument("--once", action="store_true", help="run one lakeFS check and exit")
    p.add_argument("--poll-minutes", type=int, default=15)
    args = p.parse_args(argv)
    os.environ.setdefault("RVCE_PROJECT_ROOT", PROJECT_ROOT)
    if args.once:
        print(check_lakefs_and_launch())
        return
    sched = build_task_scheduler(poll_minutes=args.poll_minutes) if args.mode == "tasks" else build_trigger_scheduler()
    sched.start()  # blocks


if __name__ == "__main__":
    main()
