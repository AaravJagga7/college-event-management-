#!/usr/bin/env python
"""
Search for better booking models and save them as CANDIDATES (served files are never touched).

Selection uses 5-fold cross-validation on the training rows only; the held-out 20% is scored once, for the chosen
model. Writes reports/candidates/comparison.json, which scripts/retrain_candidates.py --promote and the dashboard read.
"""
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.models_hub import _attendance_scores, _budget_scores, _classifier_scores  # noqa: E402
from app.registry import registry  # noqa: E402

OUT = os.path.join("reports", "candidates")
SEED = 42
TASKS = {
    "approval": ("TARGET_accept", _classifier_scores, "roc_auc"),
    "attendance": ("TARGET_registers", _attendance_scores, "neg_mean_absolute_error"),
    "budget": ("TARGET_budget", _budget_scores, "neg_mean_absolute_error"),
}


def search_space(task: str) -> list:
    forest = {"n_estimators": [300], "max_depth": [6, 10, None], "min_samples_leaf": [2, 5, 10]}
    boosting = {"n_estimators": [150, 400], "learning_rate": [0.02, 0.05], "max_depth": [2, 3, 4]}
    hist = {"max_iter": [200, 400], "learning_rate": [0.02, 0.05], "min_samples_leaf": [10, 30]}
    if task == "approval":
        families = (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier)
    else:
        families = (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor)
    return [(families[0](random_state=SEED), forest), (families[1](random_state=SEED), forest),
            (families[2](random_state=SEED), boosting), (families[3](random_state=SEED), hist)]


def best_model(task: str, x: pd.DataFrame, y: pd.Series):
    scoring = TASKS[task][2]
    folds = (StratifiedKFold if task == "approval" else KFold)(5, shuffle=True, random_state=SEED)
    trials = []
    for estimator, grid in search_space(task):
        search = GridSearchCV(clone(estimator), grid, scoring=scoring, cv=folds, n_jobs=-1).fit(x, y)
        trials.append({"algorithm": type(estimator).__name__, "cv_score": float(search.best_score_),
                       "params": search.best_params_, "model": search.best_estimator_})
    return max(trials, key=lambda t: t["cv_score"]), trials


def main() -> None:
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    table = pd.read_csv("features_ready.csv")
    report = {"rows": len(table), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}
    for task, (target, scorer, scoring) in TASKS.items():
        served = registry.load_model(task)
        columns = list(getattr(served, "feature_names_in_", registry.get_metadata(task)["features"]))
        train, test = train_test_split(table, test_size=0.2, random_state=SEED,
                                       stratify=table[target] if task == "approval" else None)
        winner, trials = best_model(task, train[columns], train[target])
        path = os.path.join(OUT, f"{task}.joblib")
        joblib.dump(winner["model"], path)
        report["models"][task] = {
            "algorithm": winner["algorithm"], "params": winner["params"], "selection_metric": scoring,
            "cv_trials": [{k: v for k, v in t.items() if k != "model"} for t in trials],
            "served": scorer(served, test[columns], test[target]),
            "candidate": scorer(winner["model"], test[columns], test[target]),
            "candidate_path": path, "served_path": registry.get_metadata(task)["artifact_path"]}
        print(task, winner["algorithm"], "served", report["models"][task]["served"],
              "candidate", report["models"][task]["candidate"], flush=True)
    with open(os.path.join(OUT, "comparison.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Served models are unchanged.")


if __name__ == "__main__":
    main()
