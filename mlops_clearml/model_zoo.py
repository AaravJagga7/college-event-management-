"""
Model comparison experiment for the room-booking approval classifier (TARGET_accept), on the lakeFS
reference data the production champion was trained on.

Way 1 - different algorithms: 13 classifiers (linear, distance, kernel, Bayes, trees, bagging, boosting,
         neural net, soft Voting, Stacking), each with 5-fold stratified CV on the training split AND scored on the
         pipeline's fixed held-out split, compared with the production champion by paired bootstrap of the ROC-AUC gain.
Way 2 - less data -> more data: learning curves. Each model is retrained on 10% ... 100% of the training split
         (stratified subsamples, 3 repeats each) and scored on the same held-out set.

Retraining trigger link: a power-law fit to the champion algorithm's learning curve estimates how many NEW rows
are needed to gain the promotion threshold (min_improvement ROC-AUC). That is the data-volume retraining trigger;
--apply writes it to retraining.new_rows_threshold. --register-best registers the best non-champion model as a
ClearML `challenger`, which then goes through the normal champion-vs-challenger gate + human approval.

  python -m mlops_clearml.model_zoo [--apply] [--register-best] [--no-clearml]
"""

import argparse
import json
import os
import pickle
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from mlops_clearml.config import PROJECT_ROOT, load_config

OUT = os.path.join(PROJECT_ROOT, "reports", "model_zoo")
FRACTIONS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def zoo(seed: int = 42) -> Dict[str, Any]:
    from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                                  HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier,
                                  VotingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    rf_params = load_config()["models"]["room"]["params"]
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))  # noqa: E731
    rf = lambda: RandomForestClassifier(**rf_params)  # noqa: E731
    gb = lambda: GradientBoostingClassifier(random_state=seed)  # noqa: E731
    return {
        "Logistic Regression": lr(),
        "K-Nearest Neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, C=1.0, random_state=seed)),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=seed),
        "Random Forest (champion config)": rf(),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed),
        "Gradient Boosting": gb(),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=seed),
        "MLP (neural net)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                                           max_iter=800, early_stopping=True, random_state=seed)),
        "Voting (soft: LR+RF+GB)": VotingClassifier([("lr", lr()), ("rf", rf()), ("gb", gb())], voting="soft"),
        "Stacking (RF+GB+LR -> LR)": StackingClassifier([("rf", rf()), ("gb", gb()), ("lr", lr())],
                                                         final_estimator=LogisticRegression(max_iter=2000), cv=5),
    }


CHAMPION_NAME = "Random Forest (champion config)"


def holdout_metrics(model, X, y) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    p = model.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)
    return {"roc_auc": float(roc_auc_score(y, p)), "f1": float(f1_score(y, pred)), "accuracy": float(accuracy_score(y, pred))}


def compare_algorithms(X_tr, y_tr, X_te, y_te, models: Dict[str, Any], cv_folds: int = 5, seed: int = 42):
    """Way 1: CV on the training split + the fixed held-out split; paired bootstrap vs the champion config."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from mlops_clearml.compare import paired_bootstrap
    from sklearn.metrics import roc_auc_score
    rows, fitted, probas = [], {}, {}
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    for name, est in models.items():
        cvres = cross_validate(clone(est), X_tr, y_tr, cv=cv, scoring=["roc_auc", "f1", "accuracy"], n_jobs=-1)
        t0 = time.perf_counter()
        m = clone(est).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        row1 = X_te.iloc[:1]
        lat = []
        for _ in range(50):
            t0 = time.perf_counter(); m.predict_proba(row1); lat.append((time.perf_counter() - t0) * 1000)
        hm = holdout_metrics(m, X_te, y_te)
        fitted[name], probas[name] = m, m.predict_proba(X_te)[:, 1]
        rows.append({"model": name, "cv_roc_auc": cvres["test_roc_auc"].mean(), "cv_roc_auc_std": cvres["test_roc_auc"].std(),
                     "cv_f1": cvres["test_f1"].mean(), "cv_accuracy": cvres["test_accuracy"].mean(),
                     **{f"holdout_{k}": v for k, v in hm.items()}, "fit_seconds": fit_s,
                     "p95_latency_ms": float(np.percentile(lat, 95)), "size_kb": len(pickle.dumps(m)) / 1024})
    table = pd.DataFrame(rows)
    champ = probas[CHAMPION_NAME]
    boots = []
    for name in table["model"]:
        b = paired_bootstrap(y_te, champ, probas[name], roc_auc_score, True, 1000) if name != CHAMPION_NAME else \
            {"gain": 0.0, "ci_low": 0.0, "ci_high": 0.0, "significant": False}
        boots.append(b)
    table["auc_gain_vs_champion"] = [b["gain"] for b in boots]
    table["gain_ci_low"] = [b["ci_low"] for b in boots]
    table["gain_ci_high"] = [b["ci_high"] for b in boots]
    table["significantly_better"] = [b["significant"] for b in boots]
    return table.sort_values("holdout_roc_auc", ascending=False).reset_index(drop=True), fitted


def learning_curves(X_tr, y_tr, X_te, y_te, models: Dict[str, Any], fractions: List[float] = FRACTIONS,
                    repeats: int = 3, seed: int = 42) -> pd.DataFrame:
    """Way 2: retrain on growing stratified subsets of the training split, score on the fixed held-out split."""
    from sklearn.base import clone
    from sklearn.model_selection import train_test_split
    rows = []
    for name, est in models.items():
        for frac in fractions:
            for r in range(repeats if frac < 1.0 else 1):
                if frac < 1.0:
                    Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=frac, stratify=y_tr, random_state=seed + r)
                else:
                    Xs, ys = X_tr, y_tr
                m = clone(est).fit(Xs, ys)
                rows.append({"model": name, "fraction": frac, "n_train": len(Xs), "repeat": r, **holdout_metrics(m, X_te, y_te)})
    return pd.DataFrame(rows)


def rows_needed_for_gain(curve: pd.DataFrame, target_gain: float, n_current: int) -> Dict[str, Any]:
    """Fit AUC(n) = a - b * n^-c to the mean curve; how many extra rows until AUC rises by target_gain?"""
    from scipy.optimize import curve_fit
    mean = curve.groupby("n_train")["roc_auc"].mean()
    n, auc = mean.index.to_numpy(dtype=float), mean.to_numpy()
    f = lambda x, a, b, c: a - b * np.power(x, -c)  # noqa: E731
    try:
        (a, b, c), _ = curve_fit(f, n, auc, p0=[auc.max() + 0.02, 1.0, 0.5], bounds=([0, 0, 0.01], [1.0, 100, 3]), maxfev=20000)
    except Exception as exc:
        return {"fit": None, "error": str(exc)}
    now = f(n_current, a, b, c)
    out = {"fit": {"asymptote": float(a), "b": float(b), "c": float(c)}, "auc_at_current_n": float(now),
           "max_possible_gain": float(a - now), "target_gain": target_gain}
    if a - now <= target_gain:
        out.update(extra_rows=None, plateau=True,
                   advice=f"curve plateaus at ROC-AUC {a:.3f}: more data of the same kind cannot add {target_gain}; "
                          "retrain on drift/degradation instead of on volume")
        return out
    needed = (b / (a - (now + target_gain))) ** (1 / c)
    out.update(extra_rows=int(np.ceil(needed - n_current)), plateau=False)
    return out


# ------------------------------------------------------------------------------ plots
def plot_algorithms(table: pd.DataFrame, path: str):
    import plotly.graph_objects as go
    t = table.sort_values("holdout_roc_auc")
    colors = ["#ff4757" if m == CHAMPION_NAME else ("#0d9488" if s else "#94a3b8") for m, s in zip(t["model"], t["significantly_better"])]
    fig = go.Figure()
    fig.add_bar(y=t["model"], x=t["holdout_roc_auc"], orientation="h", marker_color=colors, name="held-out ROC-AUC",
                error_x=dict(type="data", array=t["cv_roc_auc_std"]))
    fig.add_scatter(y=t["model"], x=t["cv_roc_auc"], mode="markers", marker=dict(color="#2f3542", symbol="diamond", size=9), name="5-fold CV ROC-AUC")
    fig.update_layout(title="Way 1: algorithms on the same data (red = production champion config, teal = significantly better)",
                      template="plotly_white", height=560, xaxis=dict(range=[max(0.5, t["holdout_roc_auc"].min() - 0.05), 1]))
    fig.write_html(path, include_plotlyjs="cdn")
    return fig


def plot_learning(curves: pd.DataFrame, path: str):
    import plotly.graph_objects as go
    fig = go.Figure()
    agg = curves.groupby(["model", "n_train"])["roc_auc"].agg(["mean", "std"]).reset_index()
    for name, g in agg.groupby("model"):
        fig.add_scatter(x=g["n_train"], y=g["mean"], mode="lines+markers", name=name,
                        line=dict(width=4 if name == CHAMPION_NAME else 1.8),
                        error_y=dict(type="data", array=g["std"].fillna(0), visible=True))
    fig.update_layout(title="Way 2: less data -> more data (held-out ROC-AUC vs training rows)", template="plotly_white",
                      height=560, xaxis_title="training rows", yaxis_title="held-out ROC-AUC")
    fig.write_html(path, include_plotlyjs="cdn")
    return fig


# ------------------------------------------------------------------------------ orchestration
def load_data(tag: str = "reference-v1"):
    from feature_engineering import extract_features
    from mlops_clearml import lakefs_io, modeling
    cfg = load_config()
    client = lakefs_io.make_client()
    repo = cfg["lakefs"]["repository"]
    commit = client.tags_api.get_tag(repository=repo, tag=tag).commit_id
    feats = extract_features(lakefs_io.read_csv(client, repo, commit, cfg["lakefs"]["raw_path"])).reset_index(drop=True)
    X_tr, X_te, y_tr, y_te = modeling.split(feats, cfg["models"]["room"], cfg["split"]["test_size"], cfg["split"]["random_state"])
    return X_tr, X_te, y_tr, y_te, commit


def apply_threshold(extra_rows: int, provenance: Dict[str, Any], path: Optional[str] = None) -> None:
    """Write retraining.new_rows_threshold in configs/clearml/pipeline.yaml (text edit keeps comments)."""
    import re
    path = path or os.path.join(PROJECT_ROOT, "configs", "clearml", "pipeline.yaml")
    s = open(path).read()
    new = (f"  new_rows_threshold: {int(extra_rows)}                  # from model_zoo learning curve "
           f"({provenance['model']}, +{provenance['target_gain']} ROC-AUC, {provenance['date']})")
    s2, n = re.subn(r"^  new_rows_threshold: .*$", new, s, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError("retraining.new_rows_threshold not found in config")
    open(path, "w").write(s2)


def run(use_clearml: bool = True, apply: bool = False, register_best: bool = False, tag: str = "reference-v1") -> Dict[str, Any]:
    from datetime import date
    from mlops_lifecycle.tracking import AimRunLogger
    cfg = load_config()
    X_tr, X_te, y_tr, y_te, commit = load_data(tag)
    task = None
    if use_clearml:
        from clearml import Task
        task = Task.init(project_name=cfg["clearml"]["project"], task_name="model-zoo-comparison", task_type=Task.TaskTypes.qc,
                         reuse_last_task_id=False, auto_connect_frameworks=False)
        task.add_tags([f"lakefs:{commit[:12]}", tag, "room"])
        task.connect({"fractions": json.dumps(FRACTIONS), "repeats": 3, "cv_folds": 5, "holdout_rows": len(X_te)}, name="experiment")

    models = zoo()
    table, fitted = compare_algorithms(X_tr, y_tr, X_te, y_te, models)
    curves = learning_curves(X_tr, y_tr, X_te, y_te, models)
    target = cfg["models"]["room"]["min_improvement"]
    trigger = rows_needed_for_gain(curves[curves["model"] == CHAMPION_NAME], target, len(X_tr))
    best = table[table["model"] != CHAMPION_NAME].iloc[0]

    os.makedirs(OUT, exist_ok=True)
    table.to_csv(os.path.join(OUT, "algorithm_comparison.csv"), index=False)
    curves.to_csv(os.path.join(OUT, "learning_curves.csv"), index=False)
    f1 = plot_algorithms(table, os.path.join(OUT, "algorithm_comparison.html"))
    f2 = plot_learning(curves, os.path.join(OUT, "learning_curves.html"))
    summary = {"lakefs_commit": commit, "reference_tag": tag, "train_rows": len(X_tr), "holdout_rows": len(X_te),
               "best_non_champion": best["model"], "best_holdout_auc": float(best["holdout_roc_auc"]),
               "champion_holdout_auc": float(table.loc[table["model"] == CHAMPION_NAME, "holdout_roc_auc"].item()),
               "significantly_better_than_champion": table.loc[table["significantly_better"], "model"].tolist(),
               "retraining_trigger": trigger}

    for name in models:  # Aim: one run per model -> compare in the Aim UI (metric: holdout_roc_auc, step = n_train)
        with AimRunLogger(name=f"zoo: {name}", experiment="model_zoo_room") as ar:
            row = table[table["model"] == name].iloc[0]
            ar.log_params({"model": name, "lakefs_commit": commit[:12], "estimator": type(models[name]).__name__})
            ar.track_metrics({k: float(row[k]) for k in ("cv_roc_auc", "holdout_roc_auc", "holdout_f1", "holdout_accuracy",
                                                         "fit_seconds", "p95_latency_ms", "size_kb")})
            for n_train, g in curves[curves["model"] == name].groupby("n_train"):
                ar.track(float(g["roc_auc"].mean()), name="learning_curve_roc_auc", step=int(n_train))

    if apply and trigger.get("extra_rows"):
        apply_threshold(trigger["extra_rows"], {"model": CHAMPION_NAME, "target_gain": target, "date": date.today().isoformat()})
        summary["applied_new_rows_threshold"] = trigger["extra_rows"]

    if register_best and best["holdout_roc_auc"] > summary["champion_holdout_auc"]:
        from mlops_clearml import compare, registry
        spec = cfg["models"]["room"]
        X_full, y_full = pd.concat([X_tr, X_te]), pd.concat([y_tr, y_te])
        cand = fitted[best["model"]]
        from sklearn.base import clone
        cand = clone(models[best["model"]]).fit(X_tr, y_tr)  # train split only: the holdout stays unseen for the gate
        new = registry.register_model(task, cand, model_name=spec["model_name"], metrics=holdout_metrics(cand, X_te, y_te),
                                      lakefs_commit=commit, lakefs_repository=cfg["lakefs"]["repository"],
                                      params={"algorithm": best["model"]}, tags=[registry.STAGING, f"lakefs:{commit[:12]}", "model-zoo"],
                                      comment=f"model zoo winner: {best['model']}", project=cfg["clearml"]["project"])
        registry.mark_challenger(new, registry.challenger_models(cfg["clearml"]["project"], spec["model_name"]))
        registry.assign_project(new, cfg["clearml"]["project"])
        gate = compare.run("room", new.id, task=task, create_task=False)
        summary["registered_challenger"] = {"model_id": new.id, "algorithm": best["model"], "gate_passed": gate["passed"],
                                            "gates": {g["gate"]: g["passed"] for g in gate["gates"]}}

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    if task is not None:
        log = task.get_logger()
        for _, r in table.iterrows():
            for k in ("holdout_roc_auc", "cv_roc_auc", "holdout_f1"):
                log.report_scalar(f"algorithms: {k}", r["model"], value=float(r[k]), iteration=0)
        for (name, n), g in curves.groupby(["model", "n_train"]):
            log.report_scalar("learning curve: held-out ROC-AUC", name, value=float(g["roc_auc"].mean()), iteration=int(n))
        log.report_table("comparison", "algorithms", iteration=0, table_plot=table.round(4))
        log.report_plotly("comparison", "algorithms", iteration=0, figure=f1)
        log.report_plotly("comparison", "learning curves", iteration=0, figure=f2)
        log.report_text(json.dumps(summary, indent=2, default=str))
        for name in ("algorithm_comparison.csv", "learning_curves.csv", "summary.json"):
            task.upload_artifact(name, os.path.join(OUT, name))
        summary["clearml_task_id"] = task.id
        task.close()
    return {"summary": summary, "table": table, "curves": curves}


def main(argv=None):
    p = argparse.ArgumentParser(description="Model zoo: algorithms + learning curves for the room classifier")
    p.add_argument("--apply", action="store_true", help="write the learning-curve data trigger to the config")
    p.add_argument("--register-best", action="store_true", help="register the best non-champion as a ClearML challenger")
    p.add_argument("--no-clearml", action="store_true")
    a = p.parse_args(argv)
    res = run(not a.no_clearml, a.apply, a.register_best)
    pd.set_option("display.width", 220)
    t = res["table"]
    print(t[["model", "cv_roc_auc", "holdout_roc_auc", "holdout_f1", "auc_gain_vs_champion", "gain_ci_low", "gain_ci_high",
             "significantly_better", "fit_seconds", "p95_latency_ms", "size_kb"]].round(4).to_string(index=False))
    lc = res["curves"].groupby(["model", "n_train"])["roc_auc"].mean().unstack().round(3)
    print("\nLearning curves (held-out ROC-AUC by training rows):\n" + lc.to_string())
    print("\n" + json.dumps(res["summary"], indent=1, default=str))


if __name__ == "__main__":
    main()
