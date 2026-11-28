"""
Model testing (Deepchecks) and bias checks (Fairlearn) for the ClearML production champions,
on the lakeFS reference data (tag `reference-v1`), logged to ClearML.

Deepchecks : data_integrity (train), train_test_validation, model_evaluation  -> HTML reports + failed conditions
Fairlearn  : sensitive features = event category, faculty designation
             room (classifier) : MetricFrame (accuracy, selection rate, TPR, FPR), demographic parity ratio,
                                 equalized odds difference; ThresholdOptimizer (demographic parity) comparison
             attendance/budget : MAE, mean error (over/under-estimation) and relative error per group

  python -m mlops_clearml.model_testing [--no-clearml]
"""

import argparse
import json
import os
from typing import Any, Dict

import numpy as np
import pandas as pd

from mlops_clearml.config import PROJECT_ROOT, load_config

OUT = os.path.join(PROJECT_ROOT, "reports", "model_testing")
THRESHOLDS = {
    "demographic_parity_ratio_min": 0.80,     # four-fifths rule on selection rate
    "equalized_odds_difference_max": 0.20,
    "group_mae_ratio_max": 1.50,              # worst-group MAE / overall MAE
    "group_mean_error_pct_max": 15.0,         # systematic over/under-estimation for a group, % of group mean
}
DESIGNATION = {1: "Assistant Professor", 2: "Associate Professor", 3: "Professor"}


def _numpy2_compat() -> None:
    """deepchecks 0.19.1 (latest) still references aliases removed in NumPy 2.0; restore only those."""
    for name, value in (("Inf", np.inf), ("NINF", -np.inf), ("NaN", np.nan)):
        if name not in np.__dict__:
            setattr(np, name, value)


def sensitive_features(X: pd.DataFrame) -> pd.DataFrame:
    from mlops_lifecycle.model_card import derive_event_category
    return pd.DataFrame({"event_category": derive_event_category(X).values,
                         "faculty_designation": X["designation_level"].map(DESIGNATION).values}, index=X.index)


# ------------------------------------------------------------------------------ Fairlearn
def classification_fairness(y_true, y_pred, sf: pd.DataFrame) -> Dict[str, Any]:
    from fairlearn.metrics import (MetricFrame, demographic_parity_ratio, equalized_odds_difference,
                                   false_positive_rate, selection_rate, true_positive_rate)
    from sklearn.metrics import accuracy_score
    out = {}
    for col in sf.columns:
        mf = MetricFrame(metrics={"accuracy": accuracy_score, "selection_rate": selection_rate,
                                  "tpr": true_positive_rate, "fpr": false_positive_rate, "n": lambda yt, yp: len(yt)},
                         y_true=y_true, y_pred=y_pred, sensitive_features=sf[col])
        dpr = float(demographic_parity_ratio(y_true, y_pred, sensitive_features=sf[col]))
        eod = float(equalized_odds_difference(y_true, y_pred, sensitive_features=sf[col]))
        out[col] = {"by_group": mf.by_group.round(4).reset_index().to_dict("records"),
                    "demographic_parity_ratio": dpr, "equalized_odds_difference": eod,
                    "passed": dpr >= THRESHOLDS["demographic_parity_ratio_min"]
                    and eod <= THRESHOLDS["equalized_odds_difference_max"]}
    return out


def regression_fairness(y_true, y_pred, sf: pd.DataFrame) -> Dict[str, Any]:
    from fairlearn.metrics import MetricFrame
    from sklearn.metrics import mean_absolute_error
    y_true, y_pred = pd.Series(np.asarray(y_true), index=sf.index), pd.Series(np.asarray(y_pred), index=sf.index)
    overall_mae = float(mean_absolute_error(y_true, y_pred))
    out = {}
    for col in sf.columns:
        mf = MetricFrame(metrics={
            "mae": mean_absolute_error,
            "mean_error": lambda yt, yp: float(np.mean(np.asarray(yp) - np.asarray(yt))),        # + = overestimate
            "mean_error_pct": lambda yt, yp: float(np.mean(np.asarray(yp) - np.asarray(yt)) / max(np.mean(yt), 1e-9) * 100),
            "n": lambda yt, yp: len(yt)}, y_true=y_true, y_pred=y_pred, sensitive_features=sf[col])
        g = mf.by_group
        worst_ratio = float(g["mae"].max() / overall_mae)
        worst_bias = float(g["mean_error_pct"].abs().max())
        out[col] = {"by_group": g.round(3).reset_index().to_dict("records"), "overall_mae": overall_mae,
                    "worst_group_mae_ratio": worst_ratio, "worst_group_mean_error_pct": worst_bias,
                    "most_overestimated": str(g["mean_error_pct"].idxmax()), "most_underestimated": str(g["mean_error_pct"].idxmin()),
                    "passed": worst_ratio <= THRESHOLDS["group_mae_ratio_max"]
                    and worst_bias <= THRESHOLDS["group_mean_error_pct_max"]}
    return out


def threshold_optimizer_comparison(model, X_tr, y_tr, X_te, y_te, sf_tr, sf_te, column: str) -> Dict[str, Any]:
    """Post-processing mitigation (demographic parity) — reported for review, never auto-deployed."""
    from fairlearn.metrics import demographic_parity_ratio, equalized_odds_difference
    from fairlearn.postprocessing import ThresholdOptimizer
    from sklearn.metrics import accuracy_score, roc_auc_score
    to = ThresholdOptimizer(estimator=model, constraints="demographic_parity", predict_method="predict_proba",
                            objective="accuracy_score", prefit=True)
    to.fit(X_tr, y_tr, sensitive_features=sf_tr[column])
    mitigated = to.predict(X_te, sensitive_features=sf_te[column], random_state=0)
    base = (model.predict_proba(X_te)[:, 1] >= 0.5).astype(int)
    row = lambda pred: {"accuracy": float(accuracy_score(y_te, pred)),  # noqa: E731
                        "demographic_parity_ratio": float(demographic_parity_ratio(y_te, pred, sensitive_features=sf_te[column])),
                        "equalized_odds_difference": float(equalized_odds_difference(y_te, pred, sensitive_features=sf_te[column]))}
    return {"sensitive_feature": column, "baseline": row(base), "threshold_optimizer": row(mitigated),
            "baseline_roc_auc": float(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))}


# ------------------------------------------------------------------------------ Deepchecks
def run_deepchecks(model, X_tr, y_tr, X_te, y_te, kind: str, name: str, out_dir: str) -> Dict[str, Any]:
    _numpy2_compat()
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.suites import data_integrity, model_evaluation, train_test_validation
    cat = [c for c in X_tr.columns if c.startswith("cat_") or c.startswith("is_")]
    task = "binary" if kind == "classification" else "regression"
    train = Dataset(X_tr.assign(label=y_tr.values), label="label", cat_features=cat, label_type=task)
    test = Dataset(X_te.assign(label=y_te.values), label="label", cat_features=cat, label_type=task)
    results = {}
    os.makedirs(out_dir, exist_ok=True)
    for suite_name, suite, args in (("data_integrity", data_integrity(), {"train_dataset": train}),
                                    ("train_test_validation", train_test_validation(), {"train_dataset": train, "test_dataset": test}),
                                    ("model_evaluation", model_evaluation(), {"train_dataset": train, "test_dataset": test, "model": model})):
        res = suite.run(**args)
        path = os.path.join(out_dir, f"{name}_{suite_name}.html")
        res.save_as_html(path)
        failed = []
        for check in res.get_not_passed_checks():
            for cond in check.conditions_results:
                if not cond.is_pass():
                    failed.append({"check": check.get_header(), "condition": cond.name, "details": cond.details,
                                   "severity": str(cond.category).split(".")[-1]})
        errors = [c.get_header() for c in res.get_not_ran_checks()] if hasattr(res, "get_not_ran_checks") else []
        results[suite_name] = {"report": path, "failed_conditions": failed, "not_ran": errors,
                               "passed_checks": len(res.get_passed_checks())}
    return results


# ------------------------------------------------------------------------------ orchestration
def run(tag: str = "reference-v1", use_clearml: bool = True, deepchecks: bool = True) -> Dict[str, Any]:
    from feature_engineering import extract_features
    from mlops_clearml import lakefs_io, modeling, registry

    cfg = load_config()
    client = lakefs_io.make_client()
    repo = cfg["lakefs"]["repository"]
    commit = client.tags_api.get_tag(repository=repo, tag=tag).commit_id
    feats = extract_features(lakefs_io.read_csv(client, repo, commit, cfg["lakefs"]["raw_path"])).reset_index(drop=True)
    task = None
    if use_clearml:
        from clearml import Task
        task = Task.init(project_name=cfg["clearml"]["project"], task_name="model-testing-and-bias",
                         task_type=Task.TaskTypes.qc, reuse_last_task_id=False)
        task.add_tags([f"lakefs:{commit[:12]}", tag])
        task.connect(THRESHOLDS, name="fairness_thresholds")

    summary = {"reference_tag": tag, "reference_commit": commit, "thresholds": THRESHOLDS, "models": {}}
    for key, spec in cfg["models"].items():
        champ = registry.find_champion(cfg["clearml"]["project"], spec["model_name"])
        model = registry.load_weights(champ)
        X_tr, X_te, y_tr, y_te = modeling.split(feats, spec, cfg["split"]["test_size"], cfg["split"]["random_state"])
        cols = list(model.feature_names_in_)
        X_tr, X_te = X_tr[cols], X_te[cols]
        sf_tr, sf_te = sensitive_features(X_tr), sensitive_features(X_te)
        entry: Dict[str, Any] = {"model_id": champ.id, "model_name": spec["model_name"]}
        if spec["kind"] == "classification":
            pred = (model.predict_proba(X_te)[:, 1] >= 0.5).astype(int)
            entry["fairness"] = classification_fairness(y_te, pred, sf_te)
            entry["mitigation"] = threshold_optimizer_comparison(model, X_tr, y_tr, X_te, y_te, sf_tr, sf_te, "event_category")
        else:
            entry["fairness"] = regression_fairness(y_te, model.predict(X_te), sf_te)
        if deepchecks:
            entry["deepchecks"] = run_deepchecks(model, X_tr, y_tr, X_te, y_te, spec["kind"], key, os.path.join(OUT, "deepchecks"))
        entry["fairness_passed"] = all(v["passed"] for v in entry["fairness"].values())
        summary["models"][key] = entry

        if task is not None:
            log = task.get_logger()
            for col, f in entry["fairness"].items():
                log.report_table(f"fairness {key}", col, iteration=0, table_plot=pd.DataFrame(f["by_group"]))
                for k, v in f.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        log.report_single_value(f"{key}_{col}_{k}", v)
            for suite, r in entry.get("deepchecks", {}).items():
                log.report_single_value(f"{key}_{suite}_failed_conditions", len(r["failed_conditions"]))
                task.upload_artifact(f"deepchecks/{key}_{suite}.html", r["report"])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    if task is not None:
        task.upload_artifact("summary.json", os.path.join(OUT, "summary.json"))
        task.close()
    return summary


def print_summary(s: Dict[str, Any]) -> None:
    print(f"reference {s['reference_tag']} @ {s['reference_commit'][:12]}")
    for key, e in s["models"].items():
        print(f"\n== {key} ({e['model_name']} {e['model_id'][:8]}) — fairness {'PASS' if e['fairness_passed'] else 'FAIL'}")
        for col, f in e["fairness"].items():
            if "demographic_parity_ratio" in f:
                print(f"  {col:<20} DP ratio {f['demographic_parity_ratio']:.3f}  EO diff {f['equalized_odds_difference']:.3f}  "
                      f"{'pass' if f['passed'] else 'FAIL'}")
            else:
                print(f"  {col:<20} worst MAE ratio {f['worst_group_mae_ratio']:.2f}  worst mean error {f['worst_group_mean_error_pct']:.1f}%  "
                      f"over: {f['most_overestimated']}  under: {f['most_underestimated']}  {'pass' if f['passed'] else 'FAIL'}")
        if "mitigation" in e:
            m = e["mitigation"]
            print(f"  ThresholdOptimizer({m['sensitive_feature']}): accuracy {m['baseline']['accuracy']:.3f} -> "
                  f"{m['threshold_optimizer']['accuracy']:.3f}, DP ratio {m['baseline']['demographic_parity_ratio']:.3f} -> "
                  f"{m['threshold_optimizer']['demographic_parity_ratio']:.3f}")
        for suite, r in e.get("deepchecks", {}).items():
            fails = "; ".join(f"{c['check']}: {c['condition']}" for c in r["failed_conditions"]) or "none"
            print(f"  deepchecks {suite:<22} passed {r['passed_checks']:>2}  failed: {fails[:300]}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="reference-v1")
    p.add_argument("--no-clearml", action="store_true")
    p.add_argument("--skip-deepchecks", action="store_true")
    args = p.parse_args(argv)
    print_summary(run(args.tag, not args.no_clearml, not args.skip_deepchecks))


if __name__ == "__main__":
    main()
