"""
Event -> department router (a separate model from the faculty ranker).

Reads an event's title + description (+ format/sponsor) and predicts the organising department, so a conference such as
"IEEE International Conference on VLSI Design" is routed to Electronics & Communication Engineering and only that
department's teachers are assigned to it. Model: TF-IDF (word 1-2 grams + char 3-5 grams) + LogisticRegression.
Low-confidence predictions are not auto-routed: the API asks for the department instead.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

TEXT_COLUMNS = ["title", "description", "format", "sponsor"]


def event_text(df: pd.DataFrame) -> pd.Series:
    return (df["title"].fillna("") + " . " + df["description"].fillna("") + " . " + df["format"].fillna("").str.replace("_", " ")
            + " . " + df["sponsor"].fillna(""))


def build_model(params: Optional[Dict[str, Any]] = None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline
    p = {"C": 8.0, "max_iter": 2000, **(params or {})}
    return Pipeline([
        ("features", FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=p["C"], max_iter=p["max_iter"], class_weight="balanced")),
    ])


def time_split(events: pd.DataFrame, test_fraction: float = 0.2):
    ev = events.sort_values(["event_date", "event_id"]).reset_index(drop=True)
    cut = int(len(ev) * (1 - test_fraction))
    return ev.iloc[:cut], ev.iloc[cut:]


def train(events_train: pd.DataFrame, params: Optional[Dict[str, Any]] = None):
    model = build_model(params)
    model.fit(event_text(events_train), events_train["department"])
    return model


def predict_top(model, df: pd.DataFrame, k: int = 3) -> List[List[Dict[str, Any]]]:
    proba = model.predict_proba(event_text(df))
    classes = model.classes_
    out = []
    for row in proba:
        idx = np.argsort(row)[::-1][:k]
        out.append([{"department": classes[i], "probability": round(float(row[i]), 4)} for i in idx])
    return out


def evaluate(model, events_test: pd.DataFrame) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score
    y = events_test["department"].to_numpy()
    proba = model.predict_proba(event_text(events_test))
    classes = model.classes_
    pred = classes[proba.argmax(axis=1)]
    top2 = np.array([y[i] in classes[np.argsort(p)[::-1][:2]] for i, p in enumerate(proba)])
    per = pd.DataFrame({"department": y, "correct": pred == y}).groupby("department")["correct"].agg(["mean", "size"])
    by_format = pd.DataFrame({"format": events_test["format"].to_numpy(), "correct": pred == y}).groupby("format")["correct"].mean()
    borrowed = events_test["borrowed_topic"].to_numpy().astype(bool) if "borrowed_topic" in events_test else np.zeros(len(y), bool)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro")),
            "top2_accuracy": float(top2.mean()), "events": int(len(y)),
            "accuracy_borrowed_topic": float((pred == y)[borrowed].mean()) if borrowed.any() else None,
            "mean_confidence": float(proba.max(axis=1).mean()),
            "per_department": per.rename(columns={"mean": "recall", "size": "n"}).reset_index().round(4).to_dict("records"),
            "per_format": by_format.round(4).to_dict()}


def compare(champion, challenger, events_test: pd.DataFrame, cfg: Dict[str, Any], n_boot: int = 2000) -> Dict[str, Any]:
    """Same gates as the other models: macro-F1 +2% (relative), bootstrap-significant accuracy gain, no department's
    recall down by more than dept_tolerance, latency within limits."""
    import time
    from sklearn.metrics import f1_score
    y = events_test["department"].to_numpy()
    text = event_text(events_test)
    pa, pb = champion.predict(text), challenger.predict(text)
    fa, fb = f1_score(y, pa, average="macro"), f1_score(y, pb, average="macro")
    ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    gains = cb[idx].mean(axis=1) - ca[idx].mean(axis=1)
    lo, hi = np.quantile(gains, [0.025, 0.975])
    depts = pd.DataFrame({"department": y, "a": ca, "b": cb}).groupby("department")[["a", "b"]].agg(["mean", "size"])
    drops = {d: float(depts.loc[d, ("a", "mean")] - depts.loc[d, ("b", "mean")]) for d in depts.index
             if depts.loc[d, ("a", "size")] >= cfg["min_dept_events"]}
    lat = {}
    one = text.iloc[:1]
    for name, m in (("champion", champion), ("challenger", challenger)):
        t = []
        for _ in range(200):
            t0 = time.perf_counter(); m.predict_proba(one); t.append((time.perf_counter() - t0) * 1000)
        lat[name] = float(np.percentile(t, 95))
    rel = (fb - fa) / fa if fa else 0.0
    gates = [
        {"gate": "primary_metric", "rule": f"macro-F1 better by >= {cfg['min_relative_improvement']:.0%}", "value": rel,
         "passed": bool(rel >= cfg["min_relative_improvement"])},
        {"gate": "significance", "rule": "bootstrap 95% CI of accuracy gain > 0", "value": [float(lo), float(hi)], "passed": bool(lo > 0)},
        {"gate": "slices", "rule": f"no department recall drop > {cfg['dept_tolerance']}",
         "value": {d: v for d, v in drops.items() if v > cfg["dept_tolerance"]}, "passed": all(v <= cfg["dept_tolerance"] for v in drops.values())},
        {"gate": "latency", "rule": f"p95 <= {cfg['latency_max_p95_ms']} ms", "value": lat,
         "passed": bool(lat["challenger"] <= cfg["latency_max_p95_ms"])},
    ]
    return {"passed": all(g["passed"] for g in gates), "gates": gates,
            "metrics": {"champion": {"macro_f1": fa, "accuracy": float(ca.mean())},
                        "challenger": {"macro_f1": fb, "accuracy": float(cb.mean())}}}
