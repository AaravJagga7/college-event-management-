"""
Daily retraining trigger (scheduled by mlops_clearml.scheduler at retraining.schedule, UTC).

  1. Evidently drift + rolling MAE on the API's logged requests (serving_monitor, vs lakeFS reference tag)
  2. threshold check with minimum sample sizes:
       drift  : drift_share > drift_share_threshold, only if >= min_drift_samples logged requests
       MAE    : rolling MAE > mae_degradation_ratio x champion held-out MAE, only if >= min_labelled_samples
       data   : >= new_rows_threshold new raw rows on lakeFS main since the champion's training commit
  3. cooldown: no retrain if the last `retrain` decision is younger than cooldown_days
  4. every decision (reasons, scores, thresholds, time) is logged as a ClearML task
     `retrain-trigger-decision`, tagged decision:retrain | decision:skip | decision:cooldown
  5. on retrain: new lakeFS branch retrain-<UTC time> from main -> ClearML pipeline in challenger mode
     (trains, registers challengers, runs champion-vs-challenger) -> API /reload (shadow scores challenger)
     Promotion still needs a human `approved` tag (approve.py / ClearML UI).

  python -m mlops_clearml.retrain_trigger                 # one check
  python -m mlops_clearml.retrain_trigger --dry-run       # decide + log, never launch
  python -m mlops_clearml.retrain_trigger --force --reason "..."   # manual retrain (cooldown still applies)
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from mlops_clearml.config import PROJECT_ROOT, load_config

TASK_NAME = "retrain-trigger-decision"
STATE_FILE = os.path.join(PROJECT_ROOT, ".clearml-agent", "retrain_trigger_state.json")


# ------------------------------------------------------------------------------ pure decision logic
def evaluate(signals: Dict[str, Dict[str, Any]], new_rows: Optional[int], last_retrain_at: Optional[datetime],
             now: datetime, rcfg: Dict[str, Any], force_reason: Optional[str] = None,
             new_faculty_events: Optional[int] = None, faculty_events_threshold: int = 200) -> Dict[str, Any]:
    """
    signals[model] = {"n": logged requests, "labelled": requests with ground truth, "drift_share": float|None,
                      "rolling_mae": float|None, "champion_mae": float|None}
    """
    reasons: List[str] = []
    ignored: List[str] = []
    scores: Dict[str, Any] = {}
    for key in rcfg["monitored_models"]:
        s = signals.get(key) or {}
        n, lab = s.get("n", 0), s.get("labelled", 0)
        sc = scores.setdefault(key, {"n": n, "labelled": lab})
        if s.get("drift_share") is not None:
            sc["drift_share"] = s["drift_share"]
            if n < rcfg["min_drift_samples"]:
                ignored.append(f"{key}: drift {s['drift_share']:.3f} ignored (n={n} < {rcfg['min_drift_samples']})")
            elif s["drift_share"] > rcfg["drift_share_threshold"]:
                reasons.append(f"{key}: drift share {s['drift_share']:.3f} > {rcfg['drift_share_threshold']}")
        if s.get("rolling_mae") is not None and s.get("champion_mae"):
            ratio = s["rolling_mae"] / s["champion_mae"]
            sc.update(rolling_mae=s["rolling_mae"], champion_mae=s["champion_mae"], mae_ratio=ratio)
            if lab < rcfg["min_labelled_samples"]:
                ignored.append(f"{key}: MAE ratio {ratio:.2f} ignored (labelled={lab} < {rcfg['min_labelled_samples']})")
            elif ratio > rcfg["mae_degradation_ratio"]:
                reasons.append(f"{key}: rolling MAE {s['rolling_mae']:.1f} = {ratio:.2f}x champion "
                               f"(> {rcfg['mae_degradation_ratio']}x)")
    if new_rows is not None:
        scores["new_rows"] = new_rows
        if new_rows >= rcfg["new_rows_threshold"]:
            reasons.append(f"{new_rows} new rows on lakeFS main (>= {rcfg['new_rows_threshold']})")
    if new_faculty_events is not None:
        scores["new_faculty_events"] = new_faculty_events
        if new_faculty_events >= faculty_events_threshold:
            reasons.append(f"{new_faculty_events} new department events for the faculty ranker (>= {faculty_events_threshold})")
    if force_reason:
        reasons.append(f"manual: {force_reason}")

    decision, cooldown_until = ("retrain" if reasons else "skip"), None
    if reasons and last_retrain_at is not None:
        until = last_retrain_at + timedelta(days=rcfg["cooldown_days"])
        if now < until:
            decision, cooldown_until = "cooldown", until.isoformat(timespec="seconds")
    return {"decision": decision, "reasons": reasons, "ignored": ignored, "scores": scores,
            "cooldown_until": cooldown_until, "evaluated_at": now.isoformat(timespec="seconds"),
            "last_retrain_at": last_retrain_at.isoformat(timespec="seconds") if last_retrain_at else None}


# ------------------------------------------------------------------------------ signal collection
def collect_signals(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Fresh Evidently drift/MAE from the serving monitor + champion held-out MAE from the registry."""
    from mlops_clearml import registry, serving_monitor
    rcfg = cfg["retraining"]
    db = os.path.join(PROJECT_ROOT, rcfg["prediction_db"])
    if not os.path.isfile(db):
        return {}
    status = serving_monitor.run(db, rcfg["reference_tag"], use_clearml=False)["models"]
    out = {}
    for key in rcfg["monitored_models"]:
        s = status.get(key) or {}
        champ = registry.find_champion(cfg["clearml"]["project"], cfg["models"][key]["model_name"])
        out[key] = {"n": s.get("n", 0), "labelled": s.get("labelled", 0), "drift_share": s.get("drift_share"),
                    "rolling_mae": s.get("mae"), "champion_mae": (registry.champion_metrics(champ) or {}).get("mae"),
                    "champion_id": champ.id if champ is not None else None}
    return out


def count_new_rows(cfg: Dict[str, Any]) -> Optional[int]:
    """Raw rows at lakeFS main head minus raw rows at the attendance champion's training commit."""
    from mlops_clearml import lakefs_io, registry
    champ = registry.find_champion(cfg["clearml"]["project"], cfg["models"]["attendance"]["model_name"])
    if champ is None:
        return None
    client, repo, path = lakefs_io.make_client(), cfg["lakefs"]["repository"], cfg["lakefs"]["raw_path"]
    head = lakefs_io.resolve_ref(client, repo, cfg["lakefs"]["ref"])["commit_id"]
    trained = champ.get_metadata("lakefs_commit")
    if head == trained:
        return 0
    return int(len(lakefs_io.read_csv(client, repo, head, path)) - len(lakefs_io.read_csv(client, repo, trained, path)))


def count_new_faculty_events(cfg: Dict[str, Any]) -> Optional[int]:
    """Department events at lakeFS main head minus those at the faculty champion's training commit."""
    from mlops_clearml import lakefs_io, registry
    champ = registry.find_champion(cfg["clearml"]["project"], cfg["faculty"]["model_name"])
    if champ is None:
        return None
    client, repo, path = lakefs_io.make_client(), cfg["lakefs"]["repository"], cfg["faculty"]["lakefs"]["events_path"]
    head = lakefs_io.resolve_ref(client, repo, cfg["lakefs"]["ref"])["commit_id"]
    trained = champ.get_metadata("lakefs_commit")
    if head == trained:
        return 0
    return int(len(lakefs_io.read_csv(client, repo, head, path)) - len(lakefs_io.read_csv(client, repo, trained, path)))


def last_retrain_time(cfg: Dict[str, Any]) -> Optional[datetime]:
    """Newest `decision:retrain` task in ClearML (source of truth), falling back to the local state file."""
    try:
        from clearml import Task
        tasks = Task.get_tasks(project_name=cfg["clearml"]["project"], task_name=f"^{TASK_NAME}$",
                               tags=["decision:retrain"], task_filter={"order_by": ["-created"]})
        # only completed runs count: an interrupted retrain (task left in_progress / failed) must not start a cooldown
        times = [t.data.created for t in tasks if getattr(t.data, "created", None) and str(t.status) == "completed"]
        if times:
            newest = max(times)
            return newest if newest.tzinfo else newest.replace(tzinfo=timezone.utc)
    except Exception:
        pass
    try:
        with open(STATE_FILE) as f:
            return datetime.fromisoformat(json.load(f)["last_retrain_at"])
    except (OSError, ValueError, KeyError):
        return None


# ------------------------------------------------------------------------------ actions
def create_branch(cfg: Dict[str, Any], now: datetime) -> Dict[str, str]:
    from lakefs_sdk import models as lk
    from mlops_clearml import lakefs_io
    client, repo = lakefs_io.make_client(), cfg["lakefs"]["repository"]
    name = f"{cfg['retraining']['branch_prefix']}-{now.strftime('%Y%m%d-%H%M%S')}"
    client.branches_api.create_branch(repository=repo, branch_creation=lk.BranchCreation(name=name, source=cfg["lakefs"]["ref"]))
    commit = lakefs_io.resolve_ref(client, repo, name)["commit_id"]
    return {"branch": name, "commit": commit}


def launch_challenger_pipeline(branch: str, reason: str) -> int:
    cmd = [sys.executable, "-m", "mlops_clearml.pipeline", "--ref", branch, "--mode", "challenger"]
    from mlops_clearml.config import clean_subprocess_env
    env = clean_subprocess_env(RVCE_PROJECT_ROOT=PROJECT_ROOT, RVCE_PIPELINE_TRIGGER=reason)
    return subprocess.call(cmd, cwd=PROJECT_ROOT, env=env)


def run(dry_run: bool = False, force_reason: Optional[str] = None, use_clearml: bool = True) -> Dict[str, Any]:
    cfg = load_config()
    rcfg = cfg["retraining"]
    now = datetime.now(timezone.utc)
    task = None
    if use_clearml:
        from clearml import Task
        task = Task.init(project_name=cfg["clearml"]["project"], task_name=TASK_NAME, task_type=Task.TaskTypes.monitor,
                         reuse_last_task_id=False, auto_connect_frameworks=False)
        task.connect({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in rcfg.items()}, name="thresholds")

    signals = collect_signals(cfg)
    try:
        new_rows = count_new_rows(cfg)
    except Exception as exc:
        new_rows, signals["_new_rows_error"] = None, str(exc)
    try:
        new_fac = count_new_faculty_events(cfg)
    except Exception as exc:
        new_fac, signals["_faculty_error"] = None, str(exc)
    result = evaluate({k: v for k, v in signals.items() if not k.startswith("_")}, new_rows, last_retrain_time(cfg),
                      now, rcfg, force_reason, new_faculty_events=new_fac,
                      faculty_events_threshold=cfg["faculty"]["new_events_threshold"])
    result["dry_run"] = dry_run

    if result["decision"] == "retrain" and not dry_run:
        br = create_branch(cfg, now)
        result.update(lakefs_branch=br["branch"], lakefs_commit=br["commit"])
        if task is not None:  # record the decision before the (long) pipeline run
            task.add_tags(["decision:retrain"])
            task.flush(wait_for_uploads=True)
        rc = launch_challenger_pipeline(br["branch"], "; ".join(result["reasons"]))
        result["pipeline_exit_code"] = rc
        if rc == 0:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            with open(STATE_FILE, "w") as f:
                json.dump({"last_retrain_at": now.isoformat(), "branch": br["branch"]}, f)
        else:
            result["decision"] = "retrain-failed"
        from mlops_clearml import registry
        result["serving_reload"] = registry.notify_serving(cfg["promotion"].get("serving_reload_url")) if rc == 0 else None

    if task is not None:
        tag = f"decision:{result['decision']}" + ("-dry-run" if dry_run and result["decision"] == "retrain" else "")
        task.add_tags([tag])
        if result["decision"] == "retrain-failed":
            task.set_tags([t for t in task.get_tags() if t != "decision:retrain"] + [tag])
        task.set_parameters({"decision/decision": result["decision"], "decision/reasons": json.dumps(result["reasons"]),
                             "decision/ignored": json.dumps(result["ignored"]),
                             "decision/cooldown_until": result["cooldown_until"] or "",
                             "decision/lakefs_branch": result.get("lakefs_branch", "")})
        log = task.get_logger()
        for key, sc in result["scores"].items():
            if isinstance(sc, dict):
                for m, v in sc.items():
                    if isinstance(v, (int, float)):
                        log.report_single_value(f"{key}_{m}", v)
            elif isinstance(sc, (int, float)):
                log.report_single_value(key, sc)
        log.report_text(json.dumps(result, indent=2, default=str))
        result["clearml_task_id"] = task.id
        task.close()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Daily retraining trigger")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="add a manual reason (cooldown still applies)")
    p.add_argument("--reason", default="manual retrain request")
    p.add_argument("--no-clearml", action="store_true")
    args = p.parse_args(argv)
    os.environ.setdefault("RVCE_PROJECT_ROOT", PROJECT_ROOT)
    res = run(args.dry_run, args.reason if args.force else None, not args.no_clearml)
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
