"""
Challenger-vs-champion gate.

Both models are scored on the *same* held-out set. The challenger passes when:

* ``primary_metric`` (default ROC-AUC) improves by at least ``min_improvement``
  (absolute, default 0.01), and
* single-row inference latency does not regress by more than
  ``max_latency_regression_pct`` (default 10%), and
* serialized model size does not regress by more than
  ``max_size_regression_pct`` (default 10%).

Latency is the median of interleaved single-row predictions (alternating
champion/challenger calls so both see the same machine load). Sub-millisecond
predictions are dominated by timer noise, so a latency regression only counts if
it is also larger than ``latency_noise_floor_ms`` in absolute terms.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

METRICS = ("roc_auc", "f1", "accuracy", "precision", "recall")


@dataclass
class ComparisonThresholds:
    primary_metric: str = "roc_auc"
    min_improvement: float = 0.01
    max_latency_regression_pct: float = 10.0
    max_size_regression_pct: float = 10.0
    latency_noise_floor_ms: float = 0.5

    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]] = None) -> "ComparisonThresholds":
        cfg = cfg or {}
        return cls(**{k: type(getattr(cls, k))(v) for k, v in cfg.items() if hasattr(cls, k)})


@dataclass
class ModelStats:
    metrics: Dict[str, float]
    latency_ms: float
    size_bytes: int


@dataclass
class ComparisonResult:
    passed: bool
    bootstrap: bool
    reasons: List[str]
    challenger: ModelStats
    champion: Optional[ModelStats]
    thresholds: ComparisonThresholds
    rows: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "bootstrap": self.bootstrap,
            "reasons": self.reasons,
            "challenger": asdict(self.challenger),
            "champion": asdict(self.champion) if self.champion else None,
            "thresholds": asdict(self.thresholds),
            "rows": self.rows,
        }


def align_features(model: Any, X: Any) -> Any:
    """Select the model's own training columns (same rows) so models with different feature orders compare fairly."""
    names = getattr(model, "feature_names_in_", None)
    if names is not None and hasattr(X, "loc"):
        return X[list(names)]
    return X


def evaluate_classifier(model: Any, X: Any, y: Any) -> Dict[str, float]:
    y = np.asarray(y)
    proba = model.predict_proba(align_features(model, X))[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def model_size_bytes(model: Any) -> int:
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def measure_latency_pair(model_a: Any, model_b: Any, X: Any, n: int = 60, warmup: int = 5) -> Tuple[float, float]:
    """Median single-row latency (ms) for two models, measured interleaved."""
    row = X.iloc[:1] if hasattr(X, "iloc") else X[:1]
    row_a, row_b = align_features(model_a, row), align_features(model_b, row)
    for _ in range(warmup):
        model_a.predict(row_a)
        model_b.predict(row_b)
    a, b = [], []
    for i in range(n):
        order = (model_a, row_a, a), (model_b, row_b, b)
        for model, r, bucket in (order if i % 2 == 0 else order[::-1]):
            t0 = time.perf_counter()
            model.predict(r)
            bucket.append((time.perf_counter() - t0) * 1000)
    return float(np.median(a)), float(np.median(b))


def _pct_change(new: float, old: float) -> float:
    return 0.0 if old == 0 else (new - old) / old * 100.0


def compare_models(
    challenger: Any,
    champion: Optional[Any],
    X: Any,
    y: Any,
    thresholds: Optional[ComparisonThresholds] = None,
    *,
    latency_fn: Callable[[Any, Any, Any], Tuple[float, float]] = measure_latency_pair,
    size_fn: Callable[[Any], int] = model_size_bytes,
) -> ComparisonResult:
    t = thresholds or ComparisonThresholds()
    ch_metrics = evaluate_classifier(challenger, X, y)

    if champion is None:
        lat, _ = latency_fn(challenger, challenger, X)
        stats = ModelStats(ch_metrics, lat, size_fn(challenger))
        rows = [{"metric": m, "champion": None, "challenger": round(ch_metrics[m], 4), "delta": None, "rule": "", "status": "n/a"}
                for m in METRICS]
        return ComparisonResult(True, True, ["no champion registered yet: challenger is promoted as the first champion"],
                                stats, None, t, rows)

    cp_metrics = evaluate_classifier(champion, X, y)
    ch_lat, cp_lat = latency_fn(challenger, champion, X)
    ch_size, cp_size = size_fn(challenger), size_fn(champion)
    ch, cp = ModelStats(ch_metrics, ch_lat, ch_size), ModelStats(cp_metrics, cp_lat, cp_size)

    reasons: List[str] = []
    rows: List[Dict[str, Any]] = []
    primary = t.primary_metric
    improvement = ch_metrics[primary] - cp_metrics[primary]
    metric_ok = improvement >= t.min_improvement - 1e-12
    if not metric_ok:
        reasons.append(f"{primary} improved by {improvement:+.4f}; needs >= +{t.min_improvement:.4f}")

    for m in METRICS:
        is_primary = m == primary
        rows.append({
            "metric": m,
            "champion": round(cp_metrics[m], 4),
            "challenger": round(ch_metrics[m], 4),
            "delta": round(ch_metrics[m] - cp_metrics[m], 4),
            "rule": f">= +{t.min_improvement}" if is_primary else "info",
            "status": ("PASS" if metric_ok else "FAIL") if is_primary else "info",
        })

    lat_pct = _pct_change(ch_lat, cp_lat)
    lat_ok = not (lat_pct > t.max_latency_regression_pct and (ch_lat - cp_lat) > t.latency_noise_floor_ms)
    if not lat_ok:
        reasons.append(f"latency regressed {lat_pct:+.1f}% ({cp_lat:.3f} -> {ch_lat:.3f} ms); limit +{t.max_latency_regression_pct}%")
    rows.append({"metric": "latency_ms (median)", "champion": round(cp_lat, 4), "challenger": round(ch_lat, 4),
                 "delta": f"{lat_pct:+.1f}%", "rule": f"<= +{t.max_latency_regression_pct}%", "status": "PASS" if lat_ok else "FAIL"})

    size_pct = _pct_change(ch_size, cp_size)
    size_ok = size_pct <= t.max_size_regression_pct
    if not size_ok:
        reasons.append(f"model size regressed {size_pct:+.1f}% ({cp_size} -> {ch_size} bytes); limit +{t.max_size_regression_pct}%")
    rows.append({"metric": "size_kb", "champion": round(cp_size / 1024, 1), "challenger": round(ch_size / 1024, 1),
                 "delta": f"{size_pct:+.1f}%", "rule": f"<= +{t.max_size_regression_pct}%", "status": "PASS" if size_ok else "FAIL"})

    passed = metric_ok and lat_ok and size_ok
    if passed:
        reasons.append(f"challenger beats champion: {primary} {improvement:+.4f}, latency {lat_pct:+.1f}%, size {size_pct:+.1f}%")
    return ComparisonResult(passed, False, reasons, ch, cp, t, rows)


def comparison_markdown(result: ComparisonResult) -> str:
    lines = ["| Metric | Champion | Challenger | Delta | Rule | Status |", "|---|---|---|---|---|---|"]
    for r in result.rows:
        lines.append("| {metric} | {champion} | {challenger} | {delta} | {rule} | {status} |".format(
            **{k: ("—" if v is None else v) for k, v in r.items()}))
    verdict = "PASSED" if result.passed else "FAILED"
    return "\n".join(lines) + f"\n\n**Gate {verdict}**: " + "; ".join(result.reasons)


def comparison_figure(result: ComparisonResult):
    """Plotly figure: quality metrics side by side, plus latency/size % change."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Held-out quality", "Cost vs champion (%)"),
                        column_widths=[0.65, 0.35])
    metrics = list(METRICS)
    if result.champion:
        fig.add_trace(go.Bar(name="champion", x=metrics, y=[result.champion.metrics[m] for m in metrics],
                             marker_color="#2f3542"), row=1, col=1)
    fig.add_trace(go.Bar(name="challenger", x=metrics, y=[result.challenger.metrics[m] for m in metrics],
                         marker_color="#4ecdc4"), row=1, col=1)
    if result.champion:
        lat = _pct_change(result.challenger.latency_ms, result.champion.latency_ms)
        size = _pct_change(result.challenger.size_bytes, result.champion.size_bytes)
        limits = [result.thresholds.max_latency_regression_pct, result.thresholds.max_size_regression_pct]
        fig.add_trace(go.Bar(name="change", x=["latency", "size"], y=[lat, size], showlegend=False,
                             marker_color=["#ff4757" if v > lim else "#4ecdc4" for v, lim in zip([lat, size], limits)]),
                      row=1, col=2)
        fig.add_hline(y=max(limits), line_dash="dash", line_color="#ff4757", row=1, col=2)
    fig.update_layout(barmode="group", height=380, template="plotly_white",
                      title=f"beats_champion — {'PASS' if result.passed else 'FAIL'}")
    fig.update_yaxes(range=[0, 1.05], row=1, col=1)
    return fig
