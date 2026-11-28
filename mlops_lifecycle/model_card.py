"""
Model card rendering (Jinja2) plus the segment and fairness metrics it reports.

Fairness defaults to the event category (``event_category``), derived from the
``cat_*`` one-hot columns of the feature store, and is configurable through
``governance.fairness_column``.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")
TEMPLATE_NAME = "model_card.md.j2"
CATEGORY_COLUMNS = ["cat_academic", "cat_cultural", "cat_fun_club", "cat_sports", "cat_technical"]


def derive_event_category(df: pd.DataFrame) -> pd.Series:
    """Collapse the ``cat_*`` one-hot columns into one label (``unknown`` if none is set)."""
    present = [c for c in CATEGORY_COLUMNS if c in df.columns]
    if not present:
        return pd.Series(["unknown"] * len(df), index=df.index, name="event_category")
    onehot = df[present].fillna(0).to_numpy()
    labels = np.array([c.replace("cat_", "") for c in present])
    out = np.where(onehot.max(axis=1) > 0, labels[onehot.argmax(axis=1)], "unknown")
    return pd.Series(out, index=df.index, name="event_category")


def segment_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column == "event_category":
        return derive_event_category(df)
    if column not in df.columns:
        raise KeyError(f"fairness/segment column '{column}' not in data")
    return df[column].astype(str)


def segment_metrics(y_true: Any, y_pred: Any, y_proba: Any, segments: pd.Series, min_size: int = 5) -> List[Dict[str, Any]]:
    y_true, y_pred, y_proba = np.asarray(y_true), np.asarray(y_pred), np.asarray(y_proba)
    seg = np.asarray(segments)
    rows = []
    for name in sorted(pd.unique(seg)):
        m = seg == name
        if m.sum() < min_size:
            continue
        yt, yp, pr = y_true[m], y_pred[m], y_proba[m]
        rows.append({
            "segment": str(name),
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(yt, yp)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "roc_auc": float(roc_auc_score(yt, pr)) if len(set(yt)) > 1 else None,
            "selection_rate": float(yp.mean()),
            "tpr": float(recall_score(yt, yp, zero_division=0)) if yt.sum() > 0 else None,
        })
    return rows


def fairness_report(segment_rows: List[Dict[str, Any]], column: str, min_disparate_impact: float = 0.80) -> Dict[str, Any]:
    if not segment_rows:
        return {"column": column, "disparate_impact": 1.0, "passes_four_fifths": True, "threshold": min_disparate_impact,
                "equal_opportunity_gap": 0.0, "min_group": "n/a", "max_group": "n/a"}
    rates = {r["segment"]: r["selection_rate"] for r in segment_rows}
    tprs = [r["tpr"] for r in segment_rows if r["tpr"] is not None]
    lo, hi = min(rates, key=rates.get), max(rates, key=rates.get)
    di = rates[lo] / rates[hi] if rates[hi] > 0 else 1.0
    return {
        "column": column,
        "selection_rates": rates,
        "disparate_impact": float(di),
        "passes_four_fifths": bool(di >= min_disparate_impact),
        "threshold": min_disparate_impact,
        "equal_opportunity_gap": float(max(tprs) - min(tprs)) if tprs else 0.0,
        "min_group": lo,
        "max_group": hi,
    }


DEFAULT_INTENDED_USE = {
    "summary": ("Decision support for RVCE campus venue booking: estimates the probability that an event "
                "booking request will be accepted so coordinators can resolve clashes and capacity issues early."),
    "users": "Event coordinators, faculty leads and the campus venue office.",
    "in_scope": "RVCE 8th Mile festival and campus event bookings with the 22 engineered features of the feature store.",
    "out_of_scope": ("Fully automated rejection without human review; venues, institutions or event types not "
                     "represented in the training data; any use for evaluating individual people."),
}

DEFAULT_LIMITATIONS = [
    "Trained on a single institution's historical bookings; performance on other campuses is unknown.",
    "`fill_ratio` uses a forecast attendance at serving time, so attendance-model errors propagate into approval scores.",
    "Event categories are one-hot encoded; a category unseen at training time is treated as 'all zeros' (see drift experiment).",
    "Ground-truth labels arrive with a delay, so live accuracy is only measurable on the labelled subset of traffic.",
]


def build_model_card_context(
    *,
    model_name: str,
    version: str,
    algorithm: str,
    params: Dict[str, Any],
    target: str,
    feature_count: int,
    metrics: Dict[str, float],
    segments: List[Dict[str, Any]],
    segment_column: str,
    fairness: Dict[str, Any],
    training_data: Dict[str, Any],
    drift: Dict[str, Any],
    retraining: Dict[str, Any],
    comparison: Dict[str, Any],
    lineage: Dict[str, Any],
    owner: str,
    version_history: List[Dict[str, Any]],
    intended_use: Optional[Dict[str, str]] = None,
    limitations: Optional[List[str]] = None,
    task: str = "binary classification",
    display_name: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "details": {
            "model_name": model_name, "display_name": display_name or model_name, "version": version,
            "algorithm": algorithm, "params": params, "task": task, "target": target, "feature_count": feature_count,
        },
        "intended_use": intended_use or DEFAULT_INTENDED_USE,
        "training_data": training_data,
        "metrics": metrics,
        "segments": segments,
        "segment_column": segment_column,
        "fairness": fairness,
        "limitations": limitations or DEFAULT_LIMITATIONS,
        "drift": drift,
        "retraining": retraining,
        "comparison": comparison,
        "owner": owner,
        "lineage": lineage,
        "version_history": version_history,
    }


def render_model_card(context: Dict[str, Any], template_dir: str = TEMPLATE_DIR, template_name: str = TEMPLATE_NAME) -> str:
    env = Environment(loader=FileSystemLoader(template_dir), undefined=StrictUndefined, autoescape=select_autoescape(),  # HTML/XML only: cards are Markdown
                      trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)
    return env.get_template(template_name).render(**context)
