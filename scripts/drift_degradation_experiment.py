#!/usr/bin/env python
"""
================================================================================
Drift / Degradation Experiment (reproducible, seeded)
================================================================================
Trains the approval champion configuration once, then evaluates it on
progressively shifted copies of the held-out set:

  covariate      shift <feature> by severity x 2 std (default feature: the
                 model's most important one)
  concept        flip labels of a severity-sized fraction of rows (P(y|x) changes,
                 inputs do not)
  noise_missing  gaussian noise (severity x 0.5 std) on all numeric features +
                 severity x 30% missing values
  unseen_category  severity-sized fraction of rows get an unseen event category
                 (all cat_* one-hots = 0)

For each (scenario, severity) it records Evidently drift share, accuracy and F1,
logs one Aim run per scenario (step = severity index), plots severity vs
performance drop and drift share vs accuracy drop, and reports the drift share
at which accuracy falls by 5% (relative). The minimum over the input-drift
scenarios (concept drift moves no input feature, so it is excluded and covered
by the sensor's accuracy-drop trigger instead) is written to
config.yaml -> monitoring.retraining.drift_share_threshold.

Usage:
    python scripts/drift_degradation_experiment.py                 # full run, updates config.yaml
    python scripts/drift_degradation_experiment.py --dry-run       # no config write
    python scripts/drift_degradation_experiment.py --feature lead_days --drift-method ks
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from mlops_lifecycle.lifecycle_config import CONFIG_PATH, save_retraining_threshold  # noqa: E402
from mlops_lifecycle.model_card import CATEGORY_COLUMNS  # noqa: E402
from mlops_lifecycle.tracking import AimRunLogger, get_git_sha  # noqa: E402

TARGET = "TARGET_accept"
DROP_TARGET = 0.05
SEVERITIES = [round(x, 2) for x in np.linspace(0.0, 1.0, 11)]
INPUT_DRIFT_SCENARIOS = ("covariate", "noise_missing", "unseen_category")
OUT_DIR = os.path.join("reports", "drift_experiment")


# ------------------------------------------------------------------------------
# Drift scoring
# ------------------------------------------------------------------------------
def evidently_drift_share(reference: pd.DataFrame, current: pd.DataFrame, columns: List[str]) -> float:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    from mlops_lifecycle.governance import extract_drift_summary

    dd = DataDefinition(numerical_columns=columns)
    snap = Report([DataDriftPreset(columns=columns)]).run(Dataset.from_pandas(current[columns], data_definition=dd),
                                                          Dataset.from_pandas(reference[columns], data_definition=dd))
    return float(extract_drift_summary(snap.dict())["drift_share"])


def ks_drift_share(reference: pd.DataFrame, current: pd.DataFrame, columns: List[str], alpha: float = 0.05) -> float:
    """Fast stand-in for tests: share of columns whose two-sample KS p-value < alpha."""
    from scipy.stats import ks_2samp
    drifted = 0
    for c in columns:
        a, b = reference[c].dropna(), current[c].dropna()
        if len(b) == 0 or (a.nunique() <= 1 and b.nunique() <= 1 and a.iloc[0] == b.iloc[0]):
            continue
        drifted += ks_2samp(a, b).pvalue < alpha
    return drifted / len(columns)


DRIFT_METHODS: Dict[str, Callable] = {"evidently": evidently_drift_share, "ks": ks_drift_share}


# ------------------------------------------------------------------------------
# Shift generators (all deterministic given rng)
# ------------------------------------------------------------------------------
def apply_shift(X: pd.DataFrame, y: pd.Series, scenario: str, severity: float, feature: str,
                rng: np.random.Generator, stats: Dict[str, pd.Series]):
    X, y = X.copy(), y.copy()
    if severity == 0:
        return X, y
    n = len(X)
    if scenario == "covariate":
        X[feature] = X[feature] + severity * 2.0 * stats["std"][feature]
    elif scenario == "concept":
        flip = rng.random(n) < severity * 0.5  # 50% flips at max severity = no signal left
        y = pd.Series(np.where(flip, 1 - y.values, y.values), index=y.index)
    elif scenario == "noise_missing":
        numeric = [c for c in X.columns if c not in CATEGORY_COLUMNS]
        noise = rng.normal(0, 1, size=(n, len(numeric))) * (severity * 0.5 * stats["std"][numeric].values)
        X[numeric] = X[numeric].astype(float) + noise
        mask = rng.random((n, len(numeric))) < severity * 0.30
        X[numeric] = X[numeric].mask(mask)
    elif scenario == "unseen_category":
        rows = rng.random(n) < severity
        present = [c for c in CATEGORY_COLUMNS if c in X.columns]
        X.loc[rows, present] = 0
    else:
        raise ValueError(f"unknown scenario {scenario}")
    return X, y


def drift_at_performance_drop(points: List[Dict], target_drop: float = DROP_TARGET) -> Optional[float]:
    """Linear interpolation of drift_share at the first severity step where accuracy_drop crosses target_drop."""
    pts = sorted(points, key=lambda p: p["severity"])
    for prev, cur in zip(pts, pts[1:]):
        if prev["accuracy_drop"] < target_drop <= cur["accuracy_drop"]:
            span = cur["accuracy_drop"] - prev["accuracy_drop"]
            w = (target_drop - prev["accuracy_drop"]) / span if span else 1.0
            return float(prev["drift_share"] + w * (cur["drift_share"] - prev["drift_share"]))
    if pts and pts[0]["accuracy_drop"] >= target_drop:
        return float(pts[0]["drift_share"])
    return None


# ------------------------------------------------------------------------------
# Experiment
# ------------------------------------------------------------------------------
def run_experiment(df: pd.DataFrame, *, feature: str = "auto", seed: int = 42, drift_method: str = "evidently",
                   severities: List[float] = SEVERITIES, scenarios=("covariate", "concept", "noise_missing", "unseen_category"),
                   aim_experiment: str = "drift_degradation", aim_run_factory=None, log: Callable = print,
                   model_params: Optional[Dict] = None) -> Dict:
    rng = np.random.default_rng(seed)
    cols = [c for c in df.columns if c not in ("TARGET_registers", TARGET, "TARGET_budget")]
    X_tr, X_te, y_tr, y_te = train_test_split(df[cols], df[TARGET], test_size=0.20, random_state=seed, stratify=df[TARGET])
    params = model_params or {"n_estimators": 150, "max_depth": 6, "min_samples_leaf": 3, "class_weight": "balanced"}
    model = RandomForestClassifier(**params, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)

    if feature == "auto":
        feature = cols[int(np.argmax(model.feature_importances_))]
    stats = {"std": X_tr.std().replace(0, 1.0)}
    drift_fn = DRIFT_METHODS[drift_method]

    base_pred = model.predict(X_te)
    base_acc, base_f1 = accuracy_score(y_te, base_pred), f1_score(y_te, base_pred, zero_division=0)
    log(f"baseline accuracy={base_acc:.4f} f1={base_f1:.4f}; covariate feature='{feature}'")

    results: List[Dict] = []
    aim_hashes = {}
    for scenario in scenarios:
        with AimRunLogger(name=f"drift_{scenario}", experiment=aim_experiment, run_factory=aim_run_factory) as run:
            run.log_params({"scenario": scenario, "feature": feature if scenario == "covariate" else "",
                            "seed": seed, "drift_method": drift_method, **params})
            run.set("baseline", {"accuracy": base_acc, "f1": base_f1})
            for step, sev in enumerate(severities):
                X_s, y_s = apply_shift(X_te, y_te, scenario, sev, feature, rng, stats)
                pred = model.predict(X_s)
                acc, f1 = accuracy_score(y_s, pred), f1_score(y_s, pred, zero_division=0)
                share = drift_fn(X_tr, X_s, cols)
                row = {"scenario": scenario, "severity": sev, "drift_share": share, "accuracy": acc, "f1": f1,
                       "accuracy_drop": (base_acc - acc) / base_acc, "f1_drop": (base_f1 - f1) / base_f1}
                results.append(row)
                run.track_metrics({k: row[k] for k in ("drift_share", "accuracy", "f1", "accuracy_drop", "f1_drop")},
                                  step=step, context={"scenario": scenario})
            aim_hashes[scenario] = run.hash
        log(f"  {scenario:<16} max drift={max(r['drift_share'] for r in results if r['scenario'] == scenario):.3f} "
            f"max acc drop={max(r['accuracy_drop'] for r in results if r['scenario'] == scenario):.3f}")

    crossings = {s: drift_at_performance_drop([r for r in results if r["scenario"] == s]) for s in scenarios}
    candidates = {s: v for s, v in crossings.items() if s in INPUT_DRIFT_SCENARIOS and v is not None}
    threshold, source = (min(candidates.values()), min(candidates, key=candidates.get)) if candidates else (None, None)
    return {
        "results": results, "crossings": crossings, "threshold": threshold, "threshold_scenario": source,
        "feature": feature, "baseline": {"accuracy": base_acc, "f1": base_f1}, "aim_run_hashes": aim_hashes,
        "seed": seed, "drift_method": drift_method,
    }


def plot_results(summary: Dict, path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(summary["results"])
    colors = {"covariate": "#4ecdc4", "concept": "#2f3542", "noise_missing": "#ff4757", "unseen_category": "#f59e0b"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for scenario, g in df.groupby("scenario"):
        c = colors.get(scenario, "#64748b")
        axes[0].plot(g["severity"], g["accuracy_drop"] * 100, marker="o", color=c, label=f"{scenario} (accuracy)")
        axes[0].plot(g["severity"], g["f1_drop"] * 100, ls="--", color=c, alpha=0.6, label=f"{scenario} (F1)")
        axes[1].plot(g["drift_share"], g["accuracy_drop"] * 100, marker="o", color=c, label=scenario)
    for ax in axes:
        ax.axhline(DROP_TARGET * 100, color="#94a3b8", ls=":", lw=1)
        ax.grid(alpha=0.25)
    if summary["threshold"] is not None:
        axes[1].axvline(summary["threshold"], color="#ff4757", ls="--", lw=1.2,
                        label=f"retrain threshold = {summary['threshold']:.3f}")
    axes[0].set(xlabel="drift severity", ylabel="relative performance drop (%)", title="Severity vs performance drop")
    axes[1].set(xlabel="Evidently drift share", ylabel="relative accuracy drop (%)", title="Drift score vs accuracy drop")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Approval model drift/degradation (seed {summary['seed']}, covariate feature '{summary['feature']}')")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv=None) -> Dict:
    p = argparse.ArgumentParser(description=__doc__.split("Usage:")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="features_ready.csv")
    p.add_argument("--feature", default="auto", help="feature for covariate shift (default: most important)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drift-method", choices=sorted(DRIFT_METHODS), default="evidently")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--config", default=CONFIG_PATH)
    p.add_argument("--dry-run", action="store_true", help="do not write the threshold to config")
    args = p.parse_args(argv)

    summary = run_experiment(pd.read_csv(args.data), feature=args.feature, seed=args.seed, drift_method=args.drift_method)
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(summary["results"]).to_csv(os.path.join(args.out_dir, "results.csv"), index=False)
    plot_path = plot_results(summary, os.path.join(args.out_dir, "drift_vs_performance.png"))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({k: v for k, v in summary.items() if k != "results"}, f, indent=2, default=str)

    print("\nDrift share at a 5% relative accuracy drop:")
    for s, v in summary["crossings"].items():
        note = "" if s in INPUT_DRIFT_SCENARIOS else "  (excluded: concept drift moves no inputs)"
        print(f"  {s:<16} {'never reached' if v is None else f'{v:.4f}'}{note}")
    print(f"Plot: {plot_path}")

    if summary["threshold"] is None:
        print("No input-drift scenario reached a 5% drop; config left unchanged.")
    elif args.dry_run:
        print(f"Retraining threshold = {summary['threshold']:.4f} (dry run; config not written)")
    else:
        save_retraining_threshold(summary["threshold"], {
            "source": "scripts/drift_degradation_experiment.py",
            "scenario": summary["threshold_scenario"],
            "performance_drop": DROP_TARGET,
            "covariate_feature": summary["feature"],
            "seed": summary["seed"],
            "drift_method": summary["drift_method"],
            "git_sha": get_git_sha(short=True),
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, path=args.config)
        print(f"Retraining threshold = {summary['threshold']:.4f} written to {args.config} "
              f"(monitoring.retraining.drift_share_threshold)")
    return summary


if __name__ == "__main__":
    main()
