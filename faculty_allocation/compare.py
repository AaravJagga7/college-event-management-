"""
Champion vs challenger for the faculty-allocation ranker (same promotion flow as the other models).

Holdout: the newest events (time split) at the challenger's lakeFS data commit, minus events the champion
was trained on. Gates: MRR +2% (relative) and bootstrap-significant (resampling events), no department
with >= min_dept_events losing more than dept_tolerance top-1, workload Gini not worse than gini_tolerance,
p95 latency of scoring one event's candidates within limits (interleaved timing).
"""

import json
import os
import pickle
import timeit
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from faculty_allocation import core


def bootstrap_mrr_gain(ranks_a: pd.DataFrame, ranks_b: pd.DataFrame, n: int = 2000, seed: int = 42,
                       alpha: float = 0.05) -> Dict[str, float]:
    m = ranks_a[["event_id", "rank"]].merge(ranks_b[["event_id", "rank"]], on="event_id", suffixes=("_a", "_b"))
    ra, rb = 1.0 / m["rank_a"].to_numpy(), 1.0 / m["rank_b"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), (n, len(m)))
    gains = rb[idx].mean(axis=1) - ra[idx].mean(axis=1)
    lo, hi = np.quantile(gains, [alpha / 2, 1 - alpha / 2])
    return {"gain": float(rb.mean() - ra.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_value_no_improvement": float(np.mean(gains <= 0)), "significant": bool(lo > 0), "events": int(len(m))}


def latency_pair(model_a, model_b, pairs: pd.DataFrame, reps: int = 200) -> Dict[str, Dict[str, float]]:
    ev = pairs[pairs["event_id"] == pairs["event_id"].iloc[0]][core.FEATURES]
    for _ in range(10):
        model_a.predict_proba(ev); model_b.predict_proba(ev)
    ta, tb = [], []
    for i in range(reps):
        order = ((model_a, ta), (model_b, tb)) if i % 2 == 0 else ((model_b, tb), (model_a, ta))
        for m, bucket in order:
            t0 = timeit.default_timer(); m.predict_proba(ev); bucket.append((timeit.default_timer() - t0) * 1000)
    return {name: {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
                   "size_kb": round(len(pickle.dumps(m)) / 1024, 1)}
            for name, m, t in (("champion", model_a, ta), ("challenger", model_b, tb))}


def compare_rankers(champion, challenger, pairs_holdout: pd.DataFrame, roster: pd.DataFrame, fcfg: Dict[str, Any],
                    latency: Optional[Dict[str, Dict[str, float]]] = None) -> Dict[str, Any]:
    ra = core.per_event_ranks(pairs_holdout, core.scores(champion, pairs_holdout))
    rb = core.per_event_ranks(pairs_holdout, core.scores(challenger, pairs_holdout))
    ma, mb = core.ranking_metrics(ra), core.ranking_metrics(rb)
    boot = bootstrap_mrr_gain(ra, rb)
    rel = (mb["mrr"] - ma["mrr"]) / ma["mrr"] if ma["mrr"] else 0.0
    da = ra.groupby("department")["rank"].agg(n="size", top1_a=lambda r: float((r == 1).mean()))
    db = rb.groupby("department")["rank"].agg(top1_b=lambda r: float((r == 1).mean()))
    dept = da.join(db).reset_index()
    dept["drop"] = dept["top1_a"] - dept["top1_b"]
    dept["gated"] = dept["n"] >= fcfg["min_dept_events"]
    dept["passed"] = ~dept["gated"] | (dept["drop"] <= fcfg["dept_tolerance"])
    wa = core.workload_balance(pairs_holdout, core.scores(champion, pairs_holdout), roster)
    wb = core.workload_balance(pairs_holdout, core.scores(challenger, pairs_holdout), roster)
    lat = latency or latency_pair(champion, challenger, pairs_holdout)
    lat_ok = (lat["challenger"]["p95_ms"] <= max(fcfg["latency_max_ratio"] * lat["champion"]["p95_ms"],
                                                 lat["champion"]["p95_ms"] + 0.5)
              and lat["challenger"]["p95_ms"] <= fcfg["latency_max_p95_ms"])
    gates = [
        {"gate": "primary_metric", "rule": f"MRR better by >= {fcfg['min_relative_improvement']:.0%}", "value": rel,
         "passed": bool(rel >= fcfg["min_relative_improvement"])},
        {"gate": "significance", "rule": "bootstrap 95% CI of MRR gain > 0 (events resampled)",
         "value": [boot["ci_low"], boot["ci_high"]], "passed": boot["significant"]},
        {"gate": "slices", "rule": f"no department (n>={fcfg['min_dept_events']}) top-1 drop > {fcfg['dept_tolerance']}",
         "value": dept[~dept["passed"]][["department", "drop"]].to_dict("records"), "passed": bool(dept["passed"].all())},
        {"gate": "fairness", "rule": f"workload Gini of top picks not worse by > {fcfg['gini_tolerance']}",
         "value": {"champion": wa["gini_top_picks"], "challenger": wb["gini_top_picks"]},
         "passed": bool(wb["gini_top_picks"] <= wa["gini_top_picks"] + fcfg["gini_tolerance"])},
        {"gate": "latency", "rule": f"p95 <= {fcfg['latency_max_ratio']}x champion and <= {fcfg['latency_max_p95_ms']} ms",
         "value": {"champion_p95_ms": lat["champion"]["p95_ms"], "challenger_p95_ms": lat["challenger"]["p95_ms"]},
         "passed": bool(lat_ok)},
    ]
    return {"passed": all(g["passed"] for g in gates), "gates": gates, "metrics": {"champion": ma, "challenger": mb},
            "bootstrap": boot, "departments": dept, "workload": {"champion": wa, "challenger": wb}, "latency": lat}


def holdout_pairs(roster, profiles, events_eval, events_champion, test_fraction):
    pairs = core.build_training_pairs(roster, profiles, events_eval)
    _, test = core.time_split(pairs, test_fraction)
    if events_champion is not None:
        champ_pairs = core.build_training_pairs(roster, profiles, events_champion)
        seen = set(core.time_split(champ_pairs, test_fraction)[0]["event_id"])
        test = test[~test["event_id"].isin(seen)]
    return test


def run(challenger_id: Optional[str] = None, task: Any = None) -> Dict[str, Any]:
    from clearml import Model
    from mlops_clearml import lakefs_io, registry
    from mlops_clearml.config import PROJECT_ROOT, load_config

    cfg = load_config()
    fcfg, project, repo = cfg["faculty"], cfg["clearml"]["project"], cfg["lakefs"]["repository"]
    champion = registry.find_champion(project, fcfg["model_name"])
    challenger = Model(challenger_id) if challenger_id else registry.find_challenger(project, fcfg["model_name"])
    if champion is None or challenger is None or champion.id == challenger.id:
        raise RuntimeError("need a production champion and a different challenger")
    client = lakefs_io.make_client()
    eval_commit, champ_commit = challenger.get_metadata("lakefs_commit"), champion.get_metadata("lakefs_commit")
    from mlops_clearml.compare import ensure_holdout_tag
    tag = ensure_holdout_tag(client, repo, cfg["comparison"]["holdout_tag_prefix"], eval_commit)
    read = lambda ref, key: lakefs_io.read_csv(client, repo, ref, fcfg["lakefs"][key])  # noqa: E731
    roster = core.load_roster_frame(read(tag, "roster_path"))
    profiles, events = read(tag, "profiles_path"), read(tag, "events_path")
    events_champ = None if champ_commit == eval_commit else read(champ_commit, "events_path")
    hold = holdout_pairs(roster, profiles, events, events_champ, fcfg["test_fraction"])
    res = compare_rankers(registry.load_weights(champion), registry.load_weights(challenger), hold, roster, fcfg)

    out_dir = os.path.join(PROJECT_ROOT, "reports", "comparison", f"faculty-{challenger.id[:8]}")
    os.makedirs(out_dir, exist_ok=True)
    res["departments"].to_csv(os.path.join(out_dir, "department_table.csv"), index=False)
    summary = {"model": "faculty", "model_name": fcfg["model_name"], "passed": res["passed"],
               "champion": {"id": champion.id, "lakefs_commit": champ_commit},
               "challenger": {"id": challenger.id, "lakefs_commit": eval_commit},
               "holdout": {"lakefs_tag": tag, "events": int(hold["event_id"].nunique())},
               **{k: res[k] for k in ("gates", "metrics", "bootstrap", "workload", "latency")}}
    with open(os.path.join(out_dir, "comparison.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    if task is not None:
        log = task.get_logger()
        for who in ("champion", "challenger"):
            for k, v in res["metrics"][who].items():
                log.report_scalar(f"faculty: {k}", who, value=float(v), iteration=0)
        log.report_table("comparison", "gates", iteration=0,
                         table_plot=pd.DataFrame([{**g, "value": json.dumps(g["value"], default=str)[:200]} for g in res["gates"]]))
        log.report_table("comparison", "departments", iteration=0, table_plot=res["departments"].round(4))
        task.upload_artifact("comparison.json", os.path.join(out_dir, "comparison.json"))
        summary["comparison_task_id"] = task.id
    challenger.set_metadata("comparison_passed", str(res["passed"]).lower())
    challenger.set_metadata("comparison_task_id", summary.get("comparison_task_id", ""))
    if res["passed"]:
        registry.set_tags(challenger, add=[registry.COMPARISON_PASSED, registry.PENDING], remove=[registry.COMPARISON_FAILED])
    else:
        registry.set_tags(challenger, add=[registry.COMPARISON_FAILED], remove=[registry.COMPARISON_PASSED, registry.PENDING])
    return summary
