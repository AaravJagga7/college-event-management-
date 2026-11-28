"""
Drift & degradation experiment (Evidently + ClearML) for the attendance and budget regressors.

Reference  : training split of the data at a lakeFS TAG (default `reference-v1`, created on the commit the
             production champions were trained on, read from the champions' ClearML metadata).
Current    : (a) REAL logged production traffic (reports/prediction_logs: predictions + delayed labels)
             (b) drift scenarios built from the held-out raw rows and pushed through the real feature
                 engineering (feature_engineering.extract_features), at severities 0 .. 1:
                   new_semester    events move to Jan-Apr 2026 (months never seen in training)
                   larger_events   registrations grow and bookings move to larger venues
                   higher_budgets  costs inflate; inputs unchanged (concept drift)
                   new_building    a new block with unseen room numbers / capacities
Models     : the ClearML `production` champions (attendance-regressor, budget-regressor).

Per (scenario, severity, model): Evidently DataDriftPreset (inputs), ValueDrift (prediction drift) and
RegressionPreset (performance, ground truth available). Outputs go to reports/drift_degradation/ and to a
ClearML task (scalars, plots, HTML report artifacts).

  python -m mlops_clearml.drift_experiment                # full run, logged to ClearML
  python -m mlops_clearml.drift_experiment --no-clearml   # local only
"""

import argparse
import json
import os
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from mlops_clearml.config import PROJECT_ROOT, load_config

OUT_DIR = os.path.join(PROJECT_ROOT, "reports", "drift_degradation")
SEVERITIES = [0.0, 0.25, 0.5, 0.75, 1.0]
MODELS = ("attendance", "budget")
MAE_DEGRADATION_LIMIT = 0.20     # alert when MAE is >20% worse than at severity 0
NEW_BUILDING = [(301, "New Academic Block Hall A", 400), (302, "New Academic Block Hall B", 800),
                (303, "New Academic Block Seminar", 220)]
LARGE_VENUES = [(100, "Main Stage", 1500), (101, "IEM Auditorium", 350), (117, "NCC Training Ground", 500)]


# ------------------------------------------------------------------------------ scenarios (raw rows in, raw rows out)
def _pick(n: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    return rng.random(n) < frac


def new_semester(raw: pd.DataFrame, sev: float, rng: np.random.Generator) -> pd.DataFrame:
    """A share `sev` of events move into the Jan-Apr 2026 semester (lead time preserved)."""
    df = raw.copy()
    m = _pick(len(df), sev, rng)
    event = pd.to_datetime(df.loc[m, "Request Date"], format="%m/%d/%Y")
    lead = event - pd.to_datetime(df.loc[m, "Request Submitted On"], format="%m/%d/%Y")
    new_event = pd.to_datetime("2026-01-05") + pd.to_timedelta(rng.integers(0, 110, m.sum()), unit="D")
    df.loc[m, "Request Date"] = new_event.strftime("%m/%d/%Y").values
    df.loc[m, "Request Submitted On"] = (new_event - lead.values).strftime("%m/%d/%Y").values
    return df


def larger_events(raw: pd.DataFrame, sev: float, rng: np.random.Generator) -> pd.DataFrame:
    """Turnout grows up to +80%; a share `sev` of events book a large venue; budgets scale per attendee."""
    df = raw.copy()
    m = _pick(len(df), sev, rng)
    venues = [LARGE_VENUES[i] for i in rng.integers(0, len(LARGE_VENUES), m.sum())]
    df.loc[m, "Requested Room No"] = [v[0] for v in venues]
    df.loc[m, "Requested Venue"] = [v[1] for v in venues]
    df.loc[m, "Room_Capacity"] = [v[2] for v in venues]
    growth = 1 + 0.8 * sev
    new_reg = np.minimum((df["Registers"] * growth).round(), (df["Room_Capacity"] * 1.2).round()).astype(int)
    df["Budget"] = (df["Budget"] * new_reg / df["Registers"].clip(lower=1)).round(-2)
    df["Registers"] = new_reg
    return df


def higher_budgets(raw: pd.DataFrame, sev: float, rng: np.random.Generator) -> pd.DataFrame:
    """Vendor/AV inflation: costs up to +50%, booking inputs unchanged (pure concept drift for budget)."""
    df = raw.copy()
    df["Budget"] = (df["Budget"] * (1 + 0.5 * sev) * rng.normal(1.0, 0.02 * sev, len(df))).round(-2)
    return df


def new_building(raw: pd.DataFrame, sev: float, rng: np.random.Generator) -> pd.DataFrame:
    """A share `sev` of bookings move to a new block whose room numbers/capacities never appeared in training."""
    df = raw.copy()
    m = _pick(len(df), sev, rng)
    rooms = [NEW_BUILDING[i] for i in rng.integers(0, len(NEW_BUILDING), m.sum())]
    df.loc[m, "Requested Room No"] = [r[0] for r in rooms]
    df.loc[m, "Requested Venue"] = [r[1] for r in rooms]
    df.loc[m, "Room_Capacity"] = [r[2] for r in rooms]
    return df


SCENARIOS: Dict[str, Callable] = {"new_semester": new_semester, "larger_events": larger_events,
                                  "higher_budgets": higher_budgets, "new_building": new_building}


# ------------------------------------------------------------------------------ evidently
def evidently_regression(reference: pd.DataFrame, current: pd.DataFrame, features: List[str],
                         target: str = "target", prediction: str = "prediction"):
    """DataDrift (inputs) + ValueDrift (prediction) + RegressionPreset (performance). Returns (summary, snapshot)."""
    from evidently import DataDefinition, Dataset, Regression, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset, RegressionPreset
    from mlops_lifecycle.governance import extract_drift_summary

    cols = features + [target, prediction]
    dd = DataDefinition(numerical_columns=cols, regression=[Regression(target=target, prediction=prediction)])
    # Small windows: Evidently's default distance metrics (fixed 0.1 threshold) are noisier than the
    # threshold below ~1000 rows and flag identical distributions; use K-S / chi-square tests there.
    stat = {"num_method": "ks", "cat_method": "chisquare"} if len(current) < 1000 else {}
    report = Report([DataDriftPreset(columns=features, **stat), ValueDrift(column=prediction), RegressionPreset()])
    snap = report.run(Dataset.from_pandas(current[cols], data_definition=dd),
                      Dataset.from_pandas(reference[cols], data_definition=dd))
    d = snap.dict()
    summary = extract_drift_summary(d)

    def metric(prefix):
        for m in d["metrics"]:
            if (m.get("metric_name") or "").startswith(prefix):
                v = m.get("value")
                return float(v["mean"]) if isinstance(v, dict) and "mean" in v else (float(v) if v is not None else None)
        return None

    drifted = []
    for m in d["metrics"]:
        name = m.get("metric_name") or ""
        if name.startswith("ValueDrift(column=") and "p_value" in name:
            col = name[len("ValueDrift(column="):].split(",")[0]
            if col in features and m.get("value") is not None and m["value"] < 0.05:
                drifted.append(col)
    return {
        "drift_share": summary["drift_share"], "drifted_columns": summary["drifted_columns"],
        "drifted_features": drifted,
        "prediction_drift_pvalue": metric(f"ValueDrift(column={prediction}"),
        "mae": metric("MAE("), "rmse": metric("RMSE("), "r2": metric("R2Score("),
    }, snap


# ------------------------------------------------------------------------------ experiment
def _features_for(model: Any) -> List[str]:
    return list(model.feature_names_in_)


def run_experiment(raw_reference: pd.DataFrame, models: Dict[str, Any], specs: Dict[str, Dict[str, Any]],
                   logged: Optional[Dict[str, pd.DataFrame]] = None, *, seed: int = 42,
                   severities: List[float] = SEVERITIES, scenarios: Optional[List[str]] = None,
                   evaluate: Callable = evidently_regression, out_dir: str = OUT_DIR) -> Dict[str, Any]:
    from feature_engineering import extract_features
    from mlops_clearml import modeling

    rng = np.random.default_rng(seed)
    cfg_split = load_config()["split"]
    feats_all = extract_features(raw_reference).reset_index(drop=True)
    # same split as training -> reference = what the champion saw, scenarios start from the held-out rows
    train_idx = modeling.split(feats_all, specs["attendance"], cfg_split["test_size"], cfg_split["random_state"])[0].index
    test_mask = ~feats_all.index.isin(train_idx)
    raw_test = raw_reference.reset_index(drop=True)[test_mask].reset_index(drop=True)

    reference = {}
    for key, model in models.items():
        ref = feats_all.loc[train_idx].copy()
        ref["target"] = ref[specs[key]["target"]]
        ref["prediction"] = model.predict(ref[_features_for(model)])
        reference[key] = ref

    rows, snapshots = [], {}
    if logged:
        for key, df in logged.items():
            if key not in models or df.empty:
                continue
            feats = _features_for(models[key])
            cur = df.dropna(subset=["label"]).assign(target=lambda x: x["label"])
            summary, snap = evaluate(reference[key], cur, [f for f in feats if f in cur.columns])
            rows.append({"scenario": "logged_production", "severity": None, "model": key, "n": len(cur), **summary})
            snapshots[("logged_production", key)] = snap

    for scen in scenarios or list(SCENARIOS):
        for sev in severities:
            shifted_raw = SCENARIOS[scen](raw_test, sev, np.random.default_rng(rng.integers(1 << 31)))
            # History features (faculty/room counts, clashes) must see the full booking history, as in
            # production: extract over reference-history + batch, keep the batch rows. Extracting the batch
            # alone shrinks the counts ~5x (300 vs 1500 rows) and fakes drift + degradation at severity 0.
            history = raw_reference.reset_index(drop=True)[~test_mask]
            combined = pd.concat([history, shifted_raw], ignore_index=True)
            cur_feats = extract_features(combined).iloc[len(history):].reset_index(drop=True)
            for key, model in models.items():
                cur = cur_feats.copy()
                cur["target"] = cur[specs[key]["target"]]
                cur["prediction"] = model.predict(cur[_features_for(model)])
                summary, snap = evaluate(reference[key], cur, _features_for(model))
                rows.append({"scenario": scen, "severity": sev, "model": key, "n": len(cur), **summary})
                if sev in (severities[0], severities[-1]):
                    snapshots[(scen, key, sev)] = snap
                    cur.assign(scenario=scen, severity=sev).to_parquet(
                        os.path.join(_ensure(out_dir, "frames"), f"{scen}_{key}_{sev:.2f}.parquet"))

    results = pd.DataFrame(rows)
    base = results[results["severity"] == severities[0]].set_index(["scenario", "model"])["mae"]
    results["mae_change_pct"] = results.apply(
        lambda r: (r["mae"] / base.get((r["scenario"], r["model"])) - 1) * 100
        if r["severity"] is not None and pd.notna(r["severity"]) and base.get((r["scenario"], r["model"])) else None, axis=1)
    results["mae_alert"] = results["mae_change_pct"].apply(lambda v: v is not None and v > MAE_DEGRADATION_LIMIT * 100)
    return {"results": results, "snapshots": snapshots}


def _ensure(*parts: str) -> str:
    path = os.path.join(*parts)
    os.makedirs(path, exist_ok=True)
    return path


# ------------------------------------------------------------------------------ plots
def plot_curves(results: pd.DataFrame, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = results[results["scenario"] != "logged_production"]
    colors = {"new_semester": "#2f3542", "larger_events": "#ff4757", "higher_budgets": "#f59e0b", "new_building": "#0d9488"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for col, key in enumerate(MODELS):
        for scen, g in r[r["model"] == key].groupby("scenario"):
            g = g.sort_values("severity")
            axes[0, col].plot(g["severity"], g["mae_change_pct"], marker="o", color=colors[scen], label=scen)
            axes[1, col].plot(g["severity"], g["drift_share"], marker="o", color=colors[scen], label=scen)
        axes[0, col].axhline(MAE_DEGRADATION_LIMIT * 100, ls="--", color="#94a3b8", lw=1, label="alert: +20% MAE")
        axes[0, col].set(title=f"{key}: MAE change vs severity", xlabel="drift severity", ylabel="MAE change (%)")
        axes[1, col].set(title=f"{key}: Evidently drift share vs severity", xlabel="drift severity", ylabel="drift share")
        for ax in axes[:, col]:
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    fig.suptitle("Drift & degradation — production champions vs lakeFS reference")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


def plot_before_after(out_dir: str, path: str):
    """Predicted vs actual at severity 0 (before) and 1 (after) for each scenario/model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = os.path.join(out_dir, "frames")
    fig, axes = plt.subplots(len(MODELS), len(SCENARIOS), figsize=(18, 8))
    for i, key in enumerate(MODELS):
        for j, scen in enumerate(SCENARIOS):
            ax = axes[i, j]
            for sev, color, label in ((0.0, "#94a3b8", "before"), (1.0, "#ff4757", "after")):
                f = os.path.join(frames, f"{scen}_{key}_{sev:.2f}.parquet")
                if os.path.isfile(f):
                    d = pd.read_parquet(f)
                    mae = (d["prediction"] - d["target"]).abs().mean()
                    ax.scatter(d["target"], d["prediction"], s=6, alpha=0.5, color=color, label=f"{label} (MAE {mae:,.0f})")
            lims = ax.get_xlim()
            ax.plot(lims, lims, ls="--", color="#2f3542", lw=0.8)
            ax.set_title(f"{key} · {scen}", fontsize=10)
            ax.set_xlabel("actual", fontsize=8); ax.set_ylabel("predicted", fontsize=8)
            ax.legend(fontsize=7)
    fig.suptitle("Before (severity 0) vs after (severity 1): predicted vs actual")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return fig


# ------------------------------------------------------------------------------ data + models
def ensure_reference_tag(client: Any, repository: str, tag: str, commit_id: str) -> str:
    from lakefs_sdk import models as lk
    try:
        existing = client.tags_api.get_tag(repository=repository, tag=tag)
        return existing.commit_id
    except Exception as exc:
        if getattr(exc, "status", None) != 404:
            raise
    client.tags_api.create_tag(repository=repository, tag_creation=lk.TagCreation(id=tag, ref=commit_id))
    return commit_id


def load_champions(cfg: Dict[str, Any]):
    from mlops_clearml import registry
    out, meta = {}, {}
    for key in MODELS:
        spec = cfg["models"][key]
        champ = registry.find_champion(cfg["clearml"]["project"], spec["model_name"])
        if champ is None:
            raise RuntimeError(f"no production model for {spec['model_name']}; run the training pipeline first")
        out[key] = registry.load_weights(champ)
        meta[key] = {"model_id": champ.id, "lakefs_commit": champ.get_metadata("lakefs_commit")}
    return out, meta


def load_logged(log_dir: str) -> Dict[str, pd.DataFrame]:
    from mlops_lifecycle.monitoring import join_delayed_labels
    from mlops_lifecycle.prediction_logger import load_labels, load_predictions
    return {k: join_delayed_labels(load_predictions(log_dir, k), load_labels(log_dir, k)) for k in MODELS}


def main(argv=None):
    p = argparse.ArgumentParser(description="Evidently drift & degradation experiment (ClearML-tracked)")
    p.add_argument("--tag", default="reference-v1", help="lakeFS tag for the reference data")
    p.add_argument("--log-dir", default=os.path.join(PROJECT_ROOT, "reports", "prediction_logs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-clearml", action="store_true")
    args = p.parse_args(argv)

    from mlops_clearml import lakefs_io
    cfg = load_config()
    task = None
    if not args.no_clearml:
        from clearml import Task
        task = Task.init(project_name=cfg["clearml"]["project"], task_name="drift-degradation-experiment",
                         task_type=Task.TaskTypes.qc, reuse_last_task_id=False)

    models, champ_meta = load_champions(cfg)
    train_commit = champ_meta["attendance"]["lakefs_commit"]
    client = lakefs_io.make_client()
    repo = cfg["lakefs"]["repository"]
    tag_commit = ensure_reference_tag(client, repo, args.tag, train_commit)
    raw_ref = lakefs_io.read_csv(client, repo, tag_commit, cfg["lakefs"]["raw_path"])
    logged = load_logged(args.log_dir)

    out = run_experiment(raw_ref, models, cfg["models"], logged, seed=args.seed)
    results = out["results"]
    _ensure(OUT_DIR)
    results.to_csv(os.path.join(OUT_DIR, "results.csv"), index=False)
    for key_tuple, snap in out["snapshots"].items():
        name = "_".join(str(k) if not isinstance(k, float) else f"sev{k:.2f}" for k in key_tuple)
        snap.save_html(os.path.join(_ensure(OUT_DIR, "evidently"), f"{name}.html"))
    curves = plot_curves(results, os.path.join(OUT_DIR, "mae_and_drift_vs_severity.png"))
    before_after = plot_before_after(OUT_DIR, os.path.join(OUT_DIR, "before_after.png"))
    summary = {"reference_tag": args.tag, "reference_commit": tag_commit, "champions": champ_meta,
               "mae_alert_limit_pct": MAE_DEGRADATION_LIMIT * 100,
               "alerts": results[results["mae_alert"]][["scenario", "model", "severity", "mae_change_pct"]].to_dict("records")}
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if task is not None:
        task.connect({"reference_tag": args.tag, "reference_commit": tag_commit, "seed": args.seed,
                      "mae_alert_limit_pct": MAE_DEGRADATION_LIMIT * 100,
                      **{f"champion_{k}": v["model_id"] for k, v in champ_meta.items()}}, name="experiment")
        task.add_tags([f"lakefs:{tag_commit[:12]}", args.tag])
        log = task.get_logger()
        for _, r in results.iterrows():
            if r["scenario"] == "logged_production":
                for m in ("drift_share", "mae", "r2"):
                    if pd.notna(r[m]):
                        log.report_single_value(f"logged_{r['model']}_{m}", r[m])
                continue
            it = int(round(r["severity"] * 100))
            log.report_scalar(f"{r['model']} MAE", r["scenario"], value=r["mae"], iteration=it)
            log.report_scalar(f"{r['model']} drift share", r["scenario"], value=r["drift_share"], iteration=it)
        log.report_matplotlib_figure("drift & degradation", "MAE and drift vs severity", figure=curves, iteration=0,
                                     report_image=True)
        log.report_matplotlib_figure("drift & degradation", "before vs after", figure=before_after, iteration=0,
                                     report_image=True)
        log.report_table("results", "all", iteration=0, table_plot=results.round(4))
        for fname in os.listdir(os.path.join(OUT_DIR, "evidently")):
            task.upload_artifact(f"evidently/{fname}", artifact_object=os.path.join(OUT_DIR, "evidently", fname))
        task.upload_artifact("results.csv", artifact_object=os.path.join(OUT_DIR, "results.csv"))
        task.close()

    pd.set_option("display.width", 200)
    view = results[["scenario", "severity", "model", "n", "drift_share", "drifted_columns", "mae", "mae_change_pct", "mae_alert"]]
    print(view.round(3).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("reference_tag", "reference_commit", "alerts")}, indent=1, default=str)[:2500])
    return out


if __name__ == "__main__":
    main()
