"""
Champion vs challenger comparison (ClearML registry models, lakeFS-tagged holdout).

Holdout: the challenger's held-out split at its lakeFS data commit (tagged `holdout-<commit12>`),
minus every booking the champion was trained on, so neither model has seen a holdout row.

Gates (all must pass; then a human adds `approved`):
  primary      regression: MAE lower by >= min_relative_improvement (2%); classification: ROC-AUC +min_improvement
  significance paired bootstrap of the metric difference: 95% CI lower bound > 0
               (regression also reports a one-sided paired t-test on absolute errors)
  slices       event category, event type, faculty designation, venue size: no slice (n >= min_slice_n)
               worse than the champion beyond tolerance
  fairness     Fairlearn MetricFrame for both models: no fairness gap worse beyond tolerance
  latency      challenger p95 single-row latency <= latency_max_ratio x champion and <= latency_max_p95_ms

Outputs: comparison.json, comparison_table.csv, slice_table.csv, Evidently model-comparison HTML
(champion predictions as reference, challenger as current, same rows), all uploaded to a ClearML task.

  python -m mlops_clearml.compare --model attendance [--challenger <model_id>] [--no-clearml]
"""

import argparse
import json
import os
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mlops_clearml.config import PROJECT_ROOT, load_config

OUT = os.path.join(PROJECT_ROOT, "reports", "comparison")
TYPE_LEVEL = {1: "Normal", 2: "Important", 3: "Very important"}
DESIGNATION = {1: "Assistant Professor", 2: "Associate Professor", 3: "Professor"}


# ------------------------------------------------------------------------------ holdout + slices
def slice_columns(X: pd.DataFrame) -> pd.DataFrame:
    from mlops_lifecycle.model_card import derive_event_category
    cap = X["room_capacity"]
    return pd.DataFrame({
        "event_category": derive_event_category(X).values,
        "event_type": X["type_level"].map(TYPE_LEVEL).fillna("unknown").values,
        "faculty_designation": X["designation_level"].map(DESIGNATION).fillna("unknown").values,
        "venue_size": np.where(cap <= 150, "small (<=150)", np.where(cap <= 400, "medium (151-400)", "large (>400)")),
    }, index=X.index)


def build_holdout(raw_eval: pd.DataFrame, spec: Dict[str, Any], split_cfg: Dict[str, Any],
                  raw_champion_train: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Challenger's test split at the eval commit, excluding bookings (by SNO) in the champion's training split."""
    from feature_engineering import extract_features
    from mlops_clearml import modeling
    raw_eval = raw_eval.reset_index(drop=True)
    feats = extract_features(raw_eval).reset_index(drop=True)
    _, X_te, _, y_te = modeling.split(feats, spec, split_cfg["test_size"], split_cfg["random_state"])
    info = {"test_split_rows": int(len(X_te)), "excluded_seen_by_champion": 0}
    if raw_champion_train is not None:
        raw_c = raw_champion_train.reset_index(drop=True)
        feats_c = extract_features(raw_c).reset_index(drop=True)
        X_tr_c = modeling.split(feats_c, spec, split_cfg["test_size"], split_cfg["random_state"])[0]
        seen = set(raw_c.loc[X_tr_c.index, "SNO"])
        keep = ~raw_eval.loc[X_te.index, "SNO"].isin(seen).values
        info["excluded_seen_by_champion"] = int((~keep).sum())
        X_te, y_te = X_te[keep], y_te[keep]
    info["holdout_rows"] = int(len(X_te))
    info["holdout_sno"] = raw_eval.loc[X_te.index, "SNO"].astype(int).tolist()
    return X_te, y_te, info


# ------------------------------------------------------------------------------ statistics
def _metric_fn(spec: Dict[str, Any]):
    from sklearn.metrics import mean_absolute_error, roc_auc_score
    return mean_absolute_error if spec["primary_metric"] == "mae" else roc_auc_score


def gain(champion_value: float, challenger_value: float, higher_is_better: bool) -> float:
    """Improvement of challenger over champion in the metric's own direction (> 0 = better)."""
    return challenger_value - champion_value if higher_is_better else champion_value - challenger_value


def paired_bootstrap(y, pred_champion, pred_challenger, metric_fn, higher_is_better: bool,
                     n_resamples: int = 2000, alpha: float = 0.05, seed: int = 42) -> Dict[str, float]:
    """Resample holdout rows (same rows for both models) and bootstrap the metric gain."""
    y, a, b = np.asarray(y), np.asarray(pred_champion), np.asarray(pred_challenger)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_resamples):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2 and metric_fn.__name__ == "roc_auc_score":
            continue
        gains.append(gain(metric_fn(y[idx], a[idx]), metric_fn(y[idx], b[idx]), higher_is_better))
    gains = np.asarray(gains)
    lo, hi = np.quantile(gains, [alpha / 2, 1 - alpha / 2])
    return {"gain": float(gain(metric_fn(y, a), metric_fn(y, b), higher_is_better)), "ci_low": float(lo),
            "ci_high": float(hi), "p_value_no_improvement": float(np.mean(gains <= 0)), "n_resamples": int(len(gains)),
            "significant": bool(lo > 0)}


def paired_ttest_abs_errors(y, pred_champion, pred_challenger) -> Dict[str, float]:
    """One-sided paired t-test: are the challenger's absolute errors smaller?"""
    from scipy.stats import ttest_rel
    y = np.asarray(y, dtype=float)
    e_a, e_b = np.abs(np.asarray(pred_champion) - y), np.abs(np.asarray(pred_challenger) - y)
    if np.allclose(e_a, e_b):
        return {"t_stat": 0.0, "p_value": 1.0, "mean_abs_error_diff": 0.0}
    res = ttest_rel(e_a, e_b, alternative="greater")
    return {"t_stat": float(res.statistic), "p_value": float(res.pvalue), "mean_abs_error_diff": float(np.mean(e_a - e_b))}


# ------------------------------------------------------------------------------ latency / size
def latency_benchmark(model: Any, X: pd.DataFrame, reps: int = 300, warmup: int = 20) -> Dict[str, float]:
    return latency_pair_benchmark(model, model, X, X, reps, warmup)["champion"]


def latency_pair_benchmark(champion: Any, challenger: Any, X_a: pd.DataFrame, X_b: pd.DataFrame,
                           reps: int = 300, warmup: int = 20) -> Dict[str, Dict[str, float]]:
    """Time both models INTERLEAVED (alternating single-row calls), so CPU contention from other jobs
    on the agent hits both equally; measuring them one after the other made identical models differ 2x."""
    import timeit
    ra, rb = X_a.iloc[:1], X_b.iloc[:1]
    for _ in range(warmup):
        champion.predict(ra)
        challenger.predict(rb)
    ta, tb = [], []
    for i in range(reps):
        pair = ((champion, ra, ta), (challenger, rb, tb))
        for model, row, bucket in (pair if i % 2 == 0 else pair[::-1]):
            t0 = timeit.default_timer()
            model.predict(row)
            bucket.append((timeit.default_timer() - t0) * 1000)
    out = {}
    for name, model, X, t in (("champion", champion, X_a, ta), ("challenger", challenger, X_b, tb)):
        batch_s = min(timeit.Timer(lambda m=model, x=X: m.predict(x)).repeat(repeat=5, number=1))
        out[name] = {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
                     "batch_rows_per_s": float(len(X) / batch_s) if batch_s > 0 else float("inf"),
                     "size_kb": round(len(pickle.dumps(model)) / 1024, 1)}
    return out


# ------------------------------------------------------------------------------ comparison
def _predict(model, X, kind):
    Xm = X[list(model.feature_names_in_)]
    return model.predict_proba(Xm)[:, 1] if kind == "classification" else model.predict(Xm)


def slice_comparison(y, pred_a, pred_b, slices: pd.DataFrame, spec: Dict[str, Any], ccfg: Dict[str, Any]) -> pd.DataFrame:
    from sklearn.metrics import accuracy_score, mean_absolute_error
    y, pred_a, pred_b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    reg = spec["kind"] == "regression"
    rows = []
    for col in [c for c in ccfg["slices"] if c in slices.columns]:
        for group, idx in slices.groupby(col).indices.items():
            if reg:
                a, b = mean_absolute_error(y[idx], pred_a[idx]), mean_absolute_error(y[idx], pred_b[idx])
                worse = (b - a) / a if a else 0.0
                ok = worse <= ccfg["slice_tolerance_rel"]
                metric = "mae"
            else:
                a = accuracy_score(y[idx], (pred_a[idx] >= 0.5).astype(int))
                b = accuracy_score(y[idx], (pred_b[idx] >= 0.5).astype(int))
                worse = a - b
                ok = worse <= ccfg["slice_tolerance_abs"]
                metric = "accuracy"
            gated = len(idx) >= ccfg["min_slice_n"]
            rows.append({"slice": col, "group": str(group), "n": int(len(idx)), "metric": metric, "champion": a,
                         "challenger": b, "worse_by": worse, "gated": gated, "passed": bool(ok or not gated)})
    return pd.DataFrame(rows)


def fairness_comparison(y, pred_a, pred_b, slices: pd.DataFrame, spec: Dict[str, Any], tol: float) -> Dict[str, Any]:
    from mlops_clearml.model_testing import classification_fairness, regression_fairness
    sf = slices[["event_category", "faculty_designation"]]
    out = {}
    if spec["kind"] == "classification":
        fa, fb = (classification_fairness(y, (np.asarray(p) >= 0.5).astype(int), sf) for p in (pred_a, pred_b))
        for col in sf.columns:
            dpr_ok = fb[col]["demographic_parity_ratio"] >= fa[col]["demographic_parity_ratio"] - tol
            eod_ok = fb[col]["equalized_odds_difference"] <= fa[col]["equalized_odds_difference"] + tol
            out[col] = {"champion": {k: fa[col][k] for k in ("demographic_parity_ratio", "equalized_odds_difference")},
                        "challenger": {k: fb[col][k] for k in ("demographic_parity_ratio", "equalized_odds_difference")},
                        "passed": bool(dpr_ok and eod_ok)}
    else:
        fa, fb = (regression_fairness(y, p, sf) for p in (pred_a, pred_b))
        for col in sf.columns:
            ratio_ok = fb[col]["worst_group_mae_ratio"] <= fa[col]["worst_group_mae_ratio"] + tol
            bias_ok = fb[col]["worst_group_mean_error_pct"] <= fa[col]["worst_group_mean_error_pct"] + tol * 100
            out[col] = {"champion": {k: fa[col][k] for k in ("worst_group_mae_ratio", "worst_group_mean_error_pct")},
                        "challenger": {k: fb[col][k] for k in ("worst_group_mae_ratio", "worst_group_mean_error_pct")},
                        "passed": bool(ratio_ok and bias_ok)}
    return out


def compare_models(champion: Any, challenger: Any, X: pd.DataFrame, y: pd.Series, spec: Dict[str, Any],
                   ccfg: Dict[str, Any], latency: Optional[Dict[str, Dict[str, float]]] = None) -> Dict[str, Any]:
    from mlops_clearml import modeling
    kind = spec["kind"]
    pa, pb = _predict(champion, X, kind), _predict(challenger, X, kind)
    ma, mb = modeling.evaluate_model(champion, X, y, kind), modeling.evaluate_model(challenger, X, y, kind)
    metric, hib = spec["primary_metric"], spec["higher_is_better"]
    g = gain(ma[metric], mb[metric], hib)
    if "min_relative_improvement" in spec:
        rel = g / abs(ma[metric]) if ma[metric] else 0.0
        primary_ok, primary_rule = rel >= spec["min_relative_improvement"], f"{metric} better by >= {spec['min_relative_improvement']:.0%}"
        primary_value = rel
    else:
        primary_ok, primary_rule = g >= spec["min_improvement"], f"{metric} better by >= {spec['min_improvement']}"
        primary_value = g
    b = ccfg["bootstrap"]
    boot = paired_bootstrap(y, pa, pb, _metric_fn(spec), hib, b["n_resamples"], b["alpha"], b["seed"])
    ttest = paired_ttest_abs_errors(y, pa, pb) if kind == "regression" else None
    slices = slice_comparison(y, pa, pb, slice_columns(X), spec, ccfg)
    fair = fairness_comparison(y, pa, pb, slice_columns(X), spec, ccfg["fairness_tolerance"])
    lat = latency or latency_pair_benchmark(champion, challenger, X[list(champion.feature_names_in_)],
                                            X[list(challenger.feature_names_in_)])
    lat_ok = (lat["challenger"]["p95_ms"] <= max(ccfg["latency_max_ratio"] * lat["champion"]["p95_ms"],
                                                 lat["champion"]["p95_ms"] + 0.5)          # 0.5 ms timer-noise floor
              and lat["challenger"]["p95_ms"] <= ccfg["latency_max_p95_ms"])
    failing_slices = slices[~slices["passed"]] if len(slices) else slices
    gates = [
        {"gate": "primary_metric", "rule": primary_rule, "value": primary_value, "passed": bool(primary_ok)},
        {"gate": "significance", "rule": f"bootstrap {100 * (1 - b['alpha']):.0f}% CI of gain > 0",
         "value": [boot["ci_low"], boot["ci_high"]], "passed": boot["significant"]},
        {"gate": "slices", "rule": f"no slice with n>={ccfg['min_slice_n']} worse beyond tolerance",
         "value": failing_slices[["slice", "group", "worse_by"]].to_dict("records"), "passed": bool(len(failing_slices) == 0)},
        {"gate": "fairness", "rule": f"no fairness gap worse by > {ccfg['fairness_tolerance']}",
         "value": {k: v["passed"] for k, v in fair.items()}, "passed": all(v["passed"] for v in fair.values())},
        {"gate": "latency", "rule": f"p95 <= {ccfg['latency_max_ratio']}x champion and <= {ccfg['latency_max_p95_ms']} ms",
         "value": {"champion_p95_ms": lat["champion"]["p95_ms"], "challenger_p95_ms": lat["challenger"]["p95_ms"]},
         "passed": bool(lat_ok)},
    ]
    table = pd.DataFrame([{"metric": k, "champion": ma[k], "challenger": mb[k],
                           "gain": gain(ma[k], mb[k], k not in ("mae", "rmse", "mape_pct"))} for k in ma] +
                         [{"metric": f"latency_{k}", "champion": lat["champion"][k], "challenger": lat["challenger"][k],
                           "gain": None} for k in ("p50_ms", "p95_ms", "size_kb")])
    return {"passed": all(g["passed"] for g in gates), "gates": gates, "metrics": {"champion": ma, "challenger": mb},
            "bootstrap": boot, "ttest_abs_errors": ttest, "fairness": fair, "latency": lat,
            "table": table, "slices": slices, "predictions": {"champion": pa, "challenger": pb}}


def evidently_comparison(y, pred_a, pred_b, kind: str, path: str) -> str:
    """Evidently model-comparison report: champion = reference, challenger = current, identical rows/targets."""
    from evidently import BinaryClassification, DataDefinition, Dataset, Regression, Report
    from evidently.presets import ClassificationPreset, RegressionPreset
    y = np.asarray(y)
    if kind == "classification":
        frames = [pd.DataFrame({"target": y.astype(int), "prediction": (np.asarray(p) >= 0.5).astype(int)}) for p in (pred_a, pred_b)]
        dd = DataDefinition(categorical_columns=["target", "prediction"],
                            classification=[BinaryClassification(target="target", prediction_labels="prediction")])
        report = Report([ClassificationPreset()])
    else:
        frames = [pd.DataFrame({"target": y.astype(float), "prediction": np.asarray(p, dtype=float)}) for p in (pred_a, pred_b)]
        dd = DataDefinition(numerical_columns=["target", "prediction"], regression=[Regression(target="target", prediction="prediction")])
        report = Report([RegressionPreset()])
    snap = report.run(Dataset.from_pandas(frames[1], data_definition=dd), Dataset.from_pandas(frames[0], data_definition=dd))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    snap.save_html(path)
    return path


def shadow_stats(db_path: str, model_key: str, challenger_id: str) -> Optional[Dict[str, Any]]:
    """Live comparison from the API's shadow deployment (challenger scored on real requests)."""
    import sqlite3
    if not os.path.isfile(db_path):
        return None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            """SELECT p.prediction, s.prediction, g.actual FROM shadow_predictions s
               JOIN predictions p ON p.request_id = s.request_id AND p.model = s.model
               JOIN ground_truth g ON g.request_id = s.request_id AND g.model = s.model
               WHERE s.model = ? AND s.challenger_id = ? AND s.status = 'ok'""", (model_key, challenger_id)).fetchall()
        n_shadow = con.execute("SELECT COUNT(*) FROM shadow_predictions WHERE model=? AND challenger_id=?",
                               (model_key, challenger_id)).fetchone()[0]
    except sqlite3.OperationalError:
        return None
    finally:
        con.close()
    out = {"shadow_requests": int(n_shadow), "labelled": len(rows)}
    if rows:
        a, b, y = (np.array(c, dtype=float) for c in zip(*rows))
        if model_key == "room":
            out.update(champion_accuracy=float(((a >= 0.5) == y).mean()), challenger_accuracy=float(((b >= 0.5) == y).mean()))
        else:
            out.update(champion_mae=float(np.abs(a - y).mean()), challenger_mae=float(np.abs(b - y).mean()))
    return out


# ------------------------------------------------------------------------------ orchestration (ClearML + lakeFS)
def ensure_holdout_tag(client: Any, repository: str, prefix: str, commit_id: str) -> str:
    from lakefs_sdk import models as lk
    tag = f"{prefix}-{commit_id[:12]}"
    try:
        client.tags_api.get_tag(repository=repository, tag=tag)
    except Exception as exc:
        if getattr(exc, "status", None) != 404:
            raise
        client.tags_api.create_tag(repository=repository, tag_creation=lk.TagCreation(id=tag, ref=commit_id))
    return tag


def run(model_key: str, challenger_id: Optional[str] = None, task: Any = None, create_task: bool = True,
        db_path: Optional[str] = None) -> Dict[str, Any]:
    from clearml import Model
    from mlops_clearml import lakefs_io, registry

    cfg = load_config()
    spec, ccfg, project = cfg["models"][model_key], cfg["comparison"], cfg["clearml"]["project"]
    champion = registry.find_champion(project, spec["model_name"])
    challenger = Model(challenger_id) if challenger_id else registry.find_challenger(project, spec["model_name"])
    if champion is None or challenger is None:
        raise RuntimeError(f"need a production champion and a challenger for {spec['model_name']}")
    if champion.id == challenger.id:
        raise RuntimeError("challenger is the current champion")

    client, repo = lakefs_io.make_client(), cfg["lakefs"]["repository"]
    eval_commit, champ_commit = challenger.get_metadata("lakefs_commit"), champion.get_metadata("lakefs_commit")
    tag = ensure_holdout_tag(client, repo, ccfg["holdout_tag_prefix"], eval_commit)
    raw_eval = lakefs_io.read_csv(client, repo, tag, cfg["lakefs"]["raw_path"])
    raw_champ = raw_eval if champ_commit == eval_commit else lakefs_io.read_csv(client, repo, champ_commit, cfg["lakefs"]["raw_path"])
    X, y, hinfo = build_holdout(raw_eval, spec, cfg["split"], raw_champ)

    m_a, m_b = registry.load_weights(champion), registry.load_weights(challenger)
    res = compare_models(m_a, m_b, X, y, spec, ccfg)
    out_dir = os.path.join(OUT, f"{model_key}-{challenger.id[:8]}")
    os.makedirs(out_dir, exist_ok=True)
    html = evidently_comparison(y, res["predictions"]["champion"], res["predictions"]["challenger"], spec["kind"],
                                os.path.join(out_dir, "evidently_model_comparison.html"))
    shadow = shadow_stats(db_path or os.path.join(PROJECT_ROOT, cfg["retraining"]["prediction_db"]), model_key, challenger.id)
    res["table"].to_csv(os.path.join(out_dir, "comparison_table.csv"), index=False)
    res["slices"].to_csv(os.path.join(out_dir, "slice_table.csv"), index=False)
    summary = {
        "model": model_key, "model_name": spec["model_name"], "passed": res["passed"],
        "champion": {"id": champion.id, "lakefs_commit": champ_commit, "task_id": champion.get_metadata("clearml_task_id")},
        "challenger": {"id": challenger.id, "lakefs_commit": eval_commit, "task_id": challenger.get_metadata("clearml_task_id")},
        "holdout": {"lakefs_tag": tag, **{k: v for k, v in hinfo.items() if k != "holdout_sno"}},
        "gates": res["gates"], "metrics": res["metrics"], "bootstrap": res["bootstrap"],
        "ttest_abs_errors": res["ttest_abs_errors"], "fairness": res["fairness"], "latency": res["latency"],
        "shadow": shadow, "evidently_report": html,
    }
    with open(os.path.join(out_dir, "comparison.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(os.path.join(out_dir, "holdout_sno.json"), "w") as f:
        json.dump(hinfo["holdout_sno"], f)

    if task is None and create_task:
        from clearml import Task
        task = Task.init(project_name=project, task_name=f"champion-vs-challenger-{model_key}", task_type=Task.TaskTypes.qc,
                         reuse_last_task_id=False)
        own_task = True
    else:
        own_task = False
    if task is not None:
        task.connect({**ccfg, "bootstrap": json.dumps(ccfg["bootstrap"]), "slices": ",".join(ccfg["slices"])}, name="comparison")
        task.set_parameters({"comparison/champion_id": champion.id, "comparison/challenger_id": challenger.id,
                             "comparison/holdout_tag": tag, "lakefs/commit_id": eval_commit})
        task.add_tags([f"lakefs:{eval_commit[:12]}", model_key, "comparison-passed" if res["passed"] else "comparison-failed"])
        log = task.get_logger()
        for _, r in res["table"].iterrows():
            for who in ("champion", "challenger"):
                log.report_scalar(f"{model_key}: {r['metric']}", who, value=float(r[who]), iteration=0)
        log.report_table("comparison", "metrics", iteration=0, table_plot=res["table"].round(4))
        log.report_table("comparison", "slices", iteration=0, table_plot=res["slices"].round(4))
        log.report_table("comparison", "gates", iteration=0,
                         table_plot=pd.DataFrame([{**g, "value": json.dumps(g["value"], default=str)[:200]} for g in res["gates"]]))
        log.report_single_value("passed", int(res["passed"]))
        log.report_single_value("bootstrap_ci_low", res["bootstrap"]["ci_low"])
        for name in ("comparison.json", "comparison_table.csv", "slice_table.csv", "evidently_model_comparison.html", "holdout_sno.json"):
            task.upload_artifact(name, os.path.join(out_dir, name))
        summary["comparison_task_id"] = task.id
        a, b = summary["champion"]["task_id"], summary["challenger"]["task_id"]
        if a and b:
            summary["clearml_compare_url"] = f"http://localhost:8080/projects/*/experiments/compare-experiments;ids={a},{b}/scalars/graph"
            log.report_text(f"Side-by-side training runs: {summary['clearml_compare_url']}")

    # record the result on the challenger in the registry
    challenger.set_metadata("comparison_passed", str(res["passed"]).lower())
    challenger.set_metadata("comparison_task_id", summary.get("comparison_task_id", ""))
    challenger.set_metadata("comparison_summary", json.dumps({g["gate"]: g["passed"] for g in res["gates"]}))
    if res["passed"]:
        registry.set_tags(challenger, add=[registry.COMPARISON_PASSED, registry.PENDING], remove=[registry.COMPARISON_FAILED])
    else:
        registry.set_tags(challenger, add=[registry.COMPARISON_FAILED], remove=[registry.COMPARISON_PASSED, registry.PENDING])
    if own_task:
        task.close()
    return summary


def print_summary(s: Dict[str, Any]) -> None:
    print(f"\n{s['model_name']}: champion {s['champion']['id'][:8]} vs challenger {s['challenger']['id'][:8]} "
          f"on {s['holdout']['holdout_rows']} holdout rows (lakeFS tag {s['holdout']['lakefs_tag']}, "
          f"{s['holdout']['excluded_seen_by_champion']} excluded as seen by champion)")
    for k in s["metrics"]["champion"]:
        print(f"  {k:<10} champion {s['metrics']['champion'][k]:>12.4f}   challenger {s['metrics']['challenger'][k]:>12.4f}")
    bt = s["bootstrap"]
    print(f"  bootstrap gain {bt['gain']:+.4f}  95% CI [{bt['ci_low']:+.4f}, {bt['ci_high']:+.4f}]  p(no improvement)={bt['p_value_no_improvement']:.3f}")
    if s["ttest_abs_errors"]:
        print(f"  paired t-test on |errors|: p={s['ttest_abs_errors']['p_value']:.4f}")
    for g in s["gates"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['gate']:<15} {g['rule']}")
    if s.get("shadow"):
        print(f"  shadow (live): {s['shadow']}")
    print(f"  => {'PASSED: waiting for a human `approved` tag' if s['passed'] else 'FAILED: challenger stays in staging'}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Champion vs challenger comparison")
    p.add_argument("--model", choices=["attendance", "budget", "room"], action="append")
    p.add_argument("--challenger", help="ClearML model id (default: newest `challenger`)")
    p.add_argument("--no-clearml", action="store_true", help="do not create a ClearML task (registry tags still updated)")
    args = p.parse_args(argv)
    for key in args.model or ["attendance", "budget", "room"]:
        print_summary(run(key, args.challenger, create_task=not args.no_clearml))


if __name__ == "__main__":
    main()
