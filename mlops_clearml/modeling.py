"""
Training / evaluation / champion comparison for the three event models.

Pure functions (no ClearML imports) so they are unit-testable; pipeline steps
wrap them and log to ClearML.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ESTIMATORS = {
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "RandomForestClassifier": RandomForestClassifier,
}


def feature_columns(features: pd.DataFrame, spec: Dict[str, Any]) -> List[str]:
    return [c for c in features.columns if c not in spec["exclude"]]


def split(features: pd.DataFrame, spec: Dict[str, Any], test_size: float, random_state: int):
    """Deterministic split shared by train, evaluate and the champion comparison (same held-out set)."""
    cols = feature_columns(features, spec)
    stratify = features[spec["target"]] if spec["kind"] == "classification" else None
    return train_test_split(features[cols], features[spec["target"]], test_size=test_size,
                            random_state=random_state, stratify=stratify)


def build_estimator(spec: Dict[str, Any]):
    return ESTIMATORS[spec["estimator"]](**spec["params"])


def train(features: pd.DataFrame, spec: Dict[str, Any], test_size: float = 0.2, random_state: int = 42):
    X_tr, X_te, y_tr, y_te = split(features, spec, test_size, random_state)
    model = build_estimator(spec).fit(X_tr, y_tr)
    train_metrics = evaluate_model(model, X_tr, y_tr, spec["kind"])
    return model, train_metrics, {"n_train": int(len(X_tr)), "n_test": int(len(X_te)), "n_features": int(X_tr.shape[1])}


def evaluate_model(model: Any, X: pd.DataFrame, y: pd.Series, kind: str) -> Dict[str, float]:
    X = X[list(model.feature_names_in_)] if hasattr(model, "feature_names_in_") else X
    if kind == "classification":
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        return {"roc_auc": float(roc_auc_score(y, proba)), "f1": float(f1_score(y, pred, zero_division=0)),
                "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0))}
    pred = model.predict(X)
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)), "mape_pct": float(mean_absolute_percentage_error(y, pred) * 100)}


def slice_metrics(model: Any, X: pd.DataFrame, y: pd.Series, kind: str) -> pd.DataFrame:
    """Metrics per event category (derived from the cat_* one-hots) on the held-out set."""
    cats = [c for c in X.columns if c.startswith("cat_")]
    rows = []
    for c in cats:
        m = X[c] == 1
        if m.sum() >= 5 and (kind == "regression" or y[m].nunique() > 1):
            rows.append({"slice": c.replace("cat_", ""), "n": int(m.sum()), **evaluate_model(model, X[m], y[m], kind)})
    return pd.DataFrame(rows)


def is_better(new: Dict[str, float], champion: Optional[Dict[str, float]], spec: Dict[str, Any]) -> Tuple[bool, str]:
    """Champion rule: primary metric must improve by >= min_improvement (direction-aware)."""
    metric = spec["primary_metric"]
    if champion is None:
        return True, f"no production champion: first model is promoted ({metric}={new[metric]:.4f})"
    delta = new[metric] - champion[metric]
    gain = delta if spec["higher_is_better"] else -delta
    better = gain >= spec["min_improvement"]
    verb = "beats" if better else "does not beat"
    return better, (f"challenger {verb} champion on {metric}: {new[metric]:.4f} vs {champion[metric]:.4f} "
                    f"(improvement {gain:+.4f}, required >= {spec['min_improvement']})")


# ------------------------------------------------------------------------------ plots (plotly dicts)
def regression_figure(y_true, y_pred, title: str) -> Dict[str, Any]:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Predicted vs actual", "Residuals"))
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", marker={"size": 4, "color": "#0d9488", "opacity": 0.6},
                             name="held-out"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line={"dash": "dash", "color": "#94a3b8"},
                             name="ideal"), row=1, col=1)
    fig.add_trace(go.Histogram(x=y_pred - y_true, nbinsx=40, marker_color="#2f3542", name="residual"), row=1, col=2)
    fig.update_layout(title=title, template="plotly_white", showlegend=False, height=380)
    return fig.to_plotly_json()


def classification_figure(y_true, proba, title: str) -> Dict[str, Any]:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from sklearn.metrics import confusion_matrix, roc_curve
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    fpr, tpr, _ = roc_curve(y_true, proba)
    cm = confusion_matrix(y_true, (proba >= 0.5).astype(int))
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC curve", "Confusion matrix (0.5)"))
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line={"color": "#0d9488"}, name="ROC"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "#94a3b8"}), row=1, col=1)
    fig.add_trace(go.Heatmap(z=cm, x=["pred reject", "pred accept"], y=["reject", "accept"], colorscale="Teal",
                             text=cm, texttemplate="%{text}", showscale=False), row=1, col=2)
    fig.update_layout(title=title, template="plotly_white", showlegend=False, height=380)
    return fig.to_plotly_json()


def importance_figure(model: Any, title: str, top: int = 15) -> Optional[Dict[str, Any]]:
    if not hasattr(model, "feature_importances_"):
        return None
    import plotly.graph_objects as go
    imp = pd.Series(model.feature_importances_, index=model.feature_names_in_).sort_values().tail(top)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#4ecdc4"))
    fig.update_layout(title=title, template="plotly_white", height=420)
    return fig.to_plotly_json()
