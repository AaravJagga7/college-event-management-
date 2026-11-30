#!/usr/bin/env python
"""
Retrain the three booking models on the current features_ready.csv WITHOUT touching the served files.

  python scripts/retrain_candidates.py                       train candidates and compare them with the served models
  python scripts/retrain_candidates.py --promote --tasks attendance budget --approver NAME --reason "..."   replace those served files
"""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.models_hub import _attendance_scores, _budget_scores, _classifier_scores  # noqa: E402
from app.registry import registry  # noqa: E402

OUT = os.path.join("reports", "candidates")
TASKS = {"approval": ("TARGET_accept", _classifier_scores), "attendance": ("TARGET_registers", _attendance_scores),
         "budget": ("TARGET_budget", _budget_scores)}


def train() -> None:
    os.makedirs(OUT, exist_ok=True)
    table = pd.read_csv("features_ready.csv")
    report = {"rows": len(table), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}
    for task, (target, scorer) in TASKS.items():
        served = registry.load_model(task)
        columns = list(getattr(served, "feature_names_in_", registry.get_metadata(task)["features"]))
        train_rows, test_rows = train_test_split(table, test_size=0.2, random_state=42,
                                                 stratify=table[target] if task == "approval" else None)
        candidate = clone(served).fit(train_rows[columns], train_rows[target])   # same algorithm and settings
        path = os.path.join(OUT, f"{task}.joblib")
        joblib.dump(candidate, path)
        report["models"][task] = {"served": scorer(served, test_rows[columns], test_rows[target]),
                                  "candidate": scorer(candidate, test_rows[columns], test_rows[target]),
                                  "candidate_path": path, "served_path": registry.get_metadata(task)["artifact_path"]}
    with open(os.path.join(OUT, "comparison.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Served models are unchanged.")


def promote(approver: str, reason: str, tasks: list) -> None:
    with open(os.path.join(OUT, "comparison.json")) as f:
        report = json.load(f)
    for task in tasks:
        entry = report["models"][task]
        shutil.copyfile(entry["candidate_path"], entry["served_path"])
    with open(os.path.join("reports", "audit_log.jsonl"), "a") as f:
        f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "retrain_candidates",
                            "action": "manual_approval", "model_name": ", ".join(tasks), "actor": approver,
                            "reason": reason}) + "\n")
    print(f"Served models replaced: {', '.join(tasks)}. Restart the dashboard to load them.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--approver")
    parser.add_argument("--reason")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), help="which served models to replace")
    args = parser.parse_args()
    os.chdir(ROOT)
    if not args.promote:
        train()
    elif args.approver and args.reason and args.tasks:
        promote(args.approver, args.reason, args.tasks)
    else:
        parser.error("--promote needs --tasks, --approver and --reason")
