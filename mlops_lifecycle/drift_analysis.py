"""
One drift calculation shared by the dashboard's Drift tab and the Evidently project "rvce-drift-analysis".

  editions   real comparison inside the (synthetic) booking data: 2025 and 2026 against 2024
  scenarios  SIMULATED changes applied to held-out rows, to show what drift looks like
Nothing here writes or replaces a model file.
"""
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

PROJECT = "rvce-drift-analysis"
SUMMARY_PATH = os.path.join("reports", "drift_analysis", "drift_summary.json")
SEED = 42
YEARS = (2024, 2025, 2026)
CALENDAR = ["month", "day_of_week", "is_saturday", "week_of_year", "is_exam_season"]
SCENARIOS = ["Bigger turnout", "Cost inflation", "Last-minute booking", "Longer events", "More room clashes"]
SEVERITY = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
PSI_WATCH, PSI_ALERT = 0.10, 0.25
TARGETS = {"approval": "TARGET_accept", "attendance": "TARGET_registers", "budget": "TARGET_budget"}
SERVED = {"approval": "cls_random_forest.joblib", "attendance": "reg_random_forest.joblib",
          "budget": "champion_budget_model.joblib"}
CURVES = [("attendance", "Bigger turnout"), ("budget", "Cost inflation")]


def psi(expected: Any, actual: Any, bins: int = 10) -> float:
    """Population Stability Index; discrete columns get one bin per value."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    values = np.unique(e)
    if len(values) <= bins:
        edges = np.concatenate([[-np.inf], (values[:-1] + values[1:]) / 2, [np.inf]])
    else:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
    pe = np.clip(np.histogram(e, edges)[0] / len(e), 1e-4, None)
    pa = np.clip(np.histogram(a, edges)[0] / len(a), 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def scenario(frame: pd.DataFrame, name: str, severity: float) -> pd.DataFrame:
    d = frame.copy()
    if name == "Bigger turnout":
        d["TARGET_registers"] = d["TARGET_registers"] * (1 + severity)
        d["fill_ratio"] = d["fill_ratio"] * (1 + severity)
    elif name == "Cost inflation":
        d["TARGET_budget"] = d["TARGET_budget"] * (1 + severity)
    elif name == "Last-minute booking":
        d["lead_days"] = np.round(d["lead_days"] * (1 - severity)).clip(lower=0)
    elif name == "Longer events":
        d["duration_min"] = np.round(d["duration_min"] * (1 + severity))
    elif name == "More room clashes":
        d["earlier_clash_count"] += (np.random.default_rng(SEED).random(len(d)) < severity).astype(int)
    return d


def load_data(raw_path: str = "rvce_8th_mile_data.csv", features_path: str = "features_ready.csv"):
    features = pd.read_csv(features_path)
    years = pd.to_datetime(pd.read_csv(raw_path)["Request Date"], format="%m/%d/%Y").dt.year
    return features, years


def load_models(models_dir: str = os.path.join("reports", "models"),
                candidates_dir: str = os.path.join("reports", "candidates")) -> Dict[str, Dict[str, Any]]:
    """Approval: the served model. Attendance and budget: the retrained candidate when there is one."""
    out = {}
    for task, served in SERVED.items():
        candidate = os.path.join(candidates_dir, f"{task}.joblib")
        use_candidate = task != "approval" and os.path.isfile(candidate)
        path = candidate if use_candidate else os.path.join(models_dir, served)
        out[task] = {"model": joblib.load(path), "source": "candidate (not served)" if use_candidate else "served"}
    return out


def feature_columns(features: pd.DataFrame) -> List[str]:
    return [c for c in features.columns if not c.startswith("TARGET") and c not in CALENDAR]


def _predict(model: Any, task: str, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, 1] if task == "approval" else model.predict(x)


def _score(task: str, y: pd.Series, prediction: np.ndarray) -> float:
    return float(roc_auc_score(y, prediction) if task == "approval" else mean_absolute_error(y, prediction))


def edition_predictions(features: pd.DataFrame, years: pd.Series, task: str, model: Any) -> Dict[int, pd.DataFrame]:
    """Train on 2024; 2024 itself is cross-validated. Returns each year's rows with a ``prediction`` column."""
    columns, target = list(model.feature_names_in_), TARGETS[task]
    first = features[years == YEARS[0]]
    inside = cross_val_predict(clone(model), first[columns], first[target], cv=KFold(5, shuffle=True, random_state=SEED),
                               method="predict_proba" if task == "approval" else "predict")
    out = {YEARS[0]: first.assign(prediction=inside[:, 1] if task == "approval" else inside)}
    fitted = clone(model).fit(first[columns], first[target])
    for year in YEARS[1:]:
        rows = features[years == year]
        out[year] = rows.assign(prediction=_predict(fitted, task, rows[columns]))
    return out


def error_curve(features: pd.DataFrame, task: str, name: str, model: Any) -> Dict[str, Any]:
    train, test = train_test_split(features, test_size=0.2, random_state=SEED, stratify=features["TARGET_accept"])
    columns, target = list(model.feature_names_in_), TARGETS[task]
    fitted = clone(model).fit(train[columns], train[target])
    errors = []
    for severity in SEVERITY:
        changed = scenario(test, name, severity)
        errors.append(_score(task, changed[target], fitted.predict(changed[columns])))
    return {"task": task, "scenario": name, "severity": SEVERITY, "mae": errors, "retrain_limit": 1.2 * errors[0]}


def summarise(features: pd.DataFrame, years: pd.Series, models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    columns = feature_columns(features)
    reference = features[years == YEARS[0]]
    train, test = train_test_split(features, test_size=0.2, random_state=SEED, stratify=features["TARGET_accept"])
    editions = {str(y): [psi(reference[c], features[years == y][c]) for c in columns] for y in YEARS[1:]}
    simulated = {"No change": [psi(train[c], test[c]) for c in columns]}
    for name in SCENARIOS:
        changed = scenario(test, name, SEVERITY[-1])
        simulated[name] = [psi(train[c], changed[c]) for c in columns]
    over_time = {}
    for task, entry in models.items():
        by_year = edition_predictions(features, years, task, entry["model"])
        over_time[task] = {"metric": "ROC-AUC" if task == "approval" else "Mean absolute error",
                           "model_source": entry["source"],
                           "values": [_score(task, by_year[y][TARGETS[task]], by_year[y]["prediction"]) for y in YEARS]}
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": int(len(features)),
            "features": columns, "psi_watch": PSI_WATCH, "psi_alert": PSI_ALERT, "years": list(YEARS),
            "data_drift_editions": editions, "data_drift_simulated": simulated, "model_drift_editions": over_time,
            "model_drift_simulated": [error_curve(features, task, name, models[task]["model"]) for task, name in CURVES]}


# ------------------------------------------------------------------------------ Evidently
def _drift_run(ws: Any, project_id: Any, current: pd.DataFrame, reference: pd.DataFrame, columns: List[str],
               name: str, tags: List[str], when: Optional[datetime]) -> None:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=columns)
    report = Report([DataDriftPreset(columns=columns, method="psi", threshold=PSI_ALERT)], tags=tags)
    snapshot = report.run(Dataset.from_pandas(current[columns], data_definition=definition),
                          Dataset.from_pandas(reference[columns], data_definition=definition),
                          timestamp=when, name=name)
    ws.add_run(project_id, snapshot, include_data=False, name=name)


def _performance_run(ws: Any, project_id: Any, task: str, current: pd.DataFrame, reference: pd.DataFrame,
                     name: str, tags: List[str], when: Optional[datetime]) -> None:
    from evidently import BinaryClassification, DataDefinition, Dataset, Regression, Report
    from evidently.presets import ClassificationPreset, RegressionPreset

    target = TARGETS[task]
    frames = [f[[target, "prediction"]].copy() for f in (current, reference)]
    if task == "approval":
        for frame in frames:
            frame["probability"] = frame["prediction"]
            frame["prediction"] = (frame["probability"] > 0.5).astype(int)
        definition = DataDefinition(categorical_columns=[target, "prediction"], numerical_columns=["probability"],
                                    classification=[BinaryClassification(target=target, prediction_labels="prediction",
                                                                         prediction_probas="probability")])
        preset = ClassificationPreset()
    else:
        definition = DataDefinition(numerical_columns=[target, "prediction"],
                                    regression=[Regression(target=target, prediction="prediction")])
        preset = RegressionPreset()
    snapshot = Report([preset], tags=tags).run(Dataset.from_pandas(frames[0], data_definition=definition),
                                               Dataset.from_pandas(frames[1], data_definition=definition),
                                               timestamp=when, name=name)
    ws.add_run(project_id, snapshot, include_data=False, name=name)


def _add_panels(project: Any) -> None:
    """Charts on the Evidently project dashboard: drifted-input share and model scores for each edition."""
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import bar_plot_panel, line_plot_panel

    def series(metric: str, tags: List[str], legend: str, labels: Optional[Dict[str, str]] = None) -> Any:
        return PanelMetric(metric=f"evidently:metric_v2:{metric}", tags=tags, metric_labels=labels or {}, legend=legend)

    share = {"value_type": "share"}
    mean = {"value_type": "mean"}
    panels = [
        ("Data drift", line_plot_panel("Share of drifted inputs by edition (vs 2024)", size="half",
         values=[series("DriftedColumnsCount", ["data-drift", "edition"], "editions", share)])),
        ("Data drift", bar_plot_panel("SIMULATED: share of drifted inputs", size="half",
         description="Bars in order: " + ", ".join(SCENARIOS),
         values=[series("DriftedColumnsCount", ["data-drift", "SIMULATED"], "scenarios", share)])),
        ("Model drift", line_plot_panel("Approval ROC-AUC by edition", size="full",
         values=[series("RocAuc", ["model-drift", "edition", "approval"], "approval")])),
        ("Model drift", line_plot_panel("Attendance mean error by edition", size="half",
         values=[series("MAE", ["model-drift", "edition", "attendance"], "attendance", mean)])),
        ("Model drift", line_plot_panel("Budget mean error by edition", size="half",
         values=[series("MAE", ["model-drift", "edition", "budget"], "budget", mean)])),
    ]
    for tab, panel in panels:
        project.dashboard.add_panel(panel, tab=tab)


def publish(workspace_path: str, features: pd.DataFrame, years: pd.Series,
            models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Recreate the generated Evidently project (only this one) with every drift report."""
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(workspace_path)
    for old in ws.search_project(PROJECT):
        if old.name == PROJECT:
            ws.delete_project(old.id)
    project = ws.create_project(PROJECT, description="Drift between fest editions and under SIMULATED scenarios. "
                                                     "Booking data is synthetic.")
    columns = feature_columns(features)
    runs = 0
    reference = features[years == YEARS[0]]
    predictions = {t: edition_predictions(features, years, t, e["model"]) for t, e in models.items()}
    for year in YEARS[1:]:
        when = datetime(year, 6, 15, tzinfo=timezone.utc)
        _drift_run(ws, project.id, features[years == year], reference, columns, f"Data drift {year} vs 2024",
                   ["data-drift", "edition"], when)
        runs += 1
        for task in models:
            _performance_run(ws, project.id, task, predictions[task][year], predictions[task][YEARS[0]],
                             f"Model drift {task} {year} vs 2024", ["model-drift", "edition", task], when)
            runs += 1
    train, test = train_test_split(features, test_size=0.2, random_state=SEED, stratify=features["TARGET_accept"])
    start = datetime.now(timezone.utc) - timedelta(minutes=len(SCENARIOS))
    for i, name in enumerate(SCENARIOS):             # one minute apart, so the panel shows one bar per scenario
        _drift_run(ws, project.id, scenario(test, name, SEVERITY[-1]), train, columns,
                   f"SIMULATED data drift: {name}", ["data-drift", "SIMULATED"], start + timedelta(minutes=i))
        runs += 1
    for task, name in CURVES:
        model = models[task]["model"]
        cols = list(model.feature_names_in_)
        fitted = clone(model).fit(train[cols], train[TARGETS[task]])
        base = test.assign(prediction=fitted.predict(test[cols]))
        changed = scenario(test, name, SEVERITY[-1])
        _performance_run(ws, project.id, task, changed.assign(prediction=fitted.predict(changed[cols])), base,
                         f"SIMULATED model drift: {name} ({task})", ["model-drift", "SIMULATED", task], None)
        runs += 1
    _add_panels(project)
    return {"project_id": str(project.id), "runs": runs}
