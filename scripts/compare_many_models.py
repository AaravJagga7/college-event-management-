#!/usr/bin/env python
"""
Compare the project's booking models with many similar algorithms on several datasets, and draw the result.

  python scripts/compare_many_models.py      -> docs/model_comparison.png and .csv

Every number is measured: 5-fold cross-validation with the same folds for every model. Each model is re-fitted from
its settings on each dataset (saved model files are only read). Approval: ROC-AUC. Attendance and budget: mean error.
"""
import os
import sys
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mlops_lifecycle import drift_analysis as drift  # noqa: E402

SEED = 42
OUT = os.path.join("docs", "model_comparison")
TITLES = {"approval": "Booking approval: ROC-AUC (higher is better)",
          "attendance": "Attendance: mean error in students (lower is better)",
          "budget": "Budget: mean error in rupees (lower is better)"}


def datasets() -> dict:
    features, years = drift.load_data()
    out = {"All editions": features, **{f"Fest {y}": features[years == y] for y in sorted(years.unique())}}
    if os.path.isfile("other_semester_event_data.csv"):
        out["Other semester"] = pd.read_csv("other_semester_event_data.csv")
    return out


def scaled(model):
    return make_pipeline(StandardScaler(), model)


def algorithms(task: str) -> dict:
    if task == "approval":
        return {"Logistic regression": scaled(LogisticRegression(max_iter=3000)),
                "K nearest neighbours": scaled(KNeighborsClassifier(15)), "Naive Bayes": scaled(GaussianNB()),
                "Support vector machine": scaled(SVC(random_state=SEED)),
                "Neural network": scaled(MLPClassifier((64, 32), max_iter=1500, random_state=SEED)),
                "Decision tree": DecisionTreeClassifier(random_state=SEED),
                "Random forest (default)": RandomForestClassifier(random_state=SEED),
                "Extra trees": ExtraTreesClassifier(random_state=SEED), "AdaBoost": AdaBoostClassifier(random_state=SEED),
                "Gradient boosting": GradientBoostingClassifier(random_state=SEED),
                "Histogram boosting": HistGradientBoostingClassifier(random_state=SEED),
                "Baseline (guess)": DummyClassifier(strategy="prior")}
    return {"Linear regression": scaled(LinearRegression()), "Ridge": scaled(Ridge()),
            "Lasso": scaled(Lasso(max_iter=20000)), "K nearest neighbours": scaled(KNeighborsRegressor(7)),
            "Support vector machine": scaled(SVR(C=100)),
            "Neural network": scaled(MLPRegressor((64, 32), max_iter=3000, random_state=SEED)),
            "Decision tree": DecisionTreeRegressor(random_state=SEED),
            "Random forest (default)": RandomForestRegressor(random_state=SEED),
            "Extra trees": ExtraTreesRegressor(random_state=SEED), "AdaBoost": AdaBoostRegressor(random_state=SEED),
            "Gradient boosting": GradientBoostingRegressor(random_state=SEED),
            "Histogram boosting": HistGradientBoostingRegressor(random_state=SEED),
            "Baseline (median)": DummyRegressor(strategy="median")}


def ours(task: str) -> dict:
    out = {"OUR served model": joblib.load(os.path.join("reports", "models", drift.SERVED[task]))}
    candidate = os.path.join("reports", "candidates", f"{task}.joblib")
    if os.path.isfile(candidate):
        out["OUR candidate"] = joblib.load(candidate)
    return out


def score(model, table: pd.DataFrame, task: str, columns: list) -> float:
    x, y = table[columns], table[drift.TARGETS[task]]
    splitter = (StratifiedKFold if task == "approval" else KFold)(5, shuffle=True, random_state=SEED)
    values = []
    for train, test in splitter.split(x, y):
        fitted = clone(model).fit(x.iloc[train], y.iloc[train])
        if task != "approval":
            values.append(mean_absolute_error(y.iloc[test], fitted.predict(x.iloc[test])))
            continue
        output = (fitted.predict_proba(x.iloc[test])[:, 1] if hasattr(fitted, "predict_proba")
                  else fitted.decision_function(x.iloc[test]))
        values.append(roc_auc_score(y.iloc[test], output))
    return float(np.mean(values))


def compare(task: str, data: dict) -> pd.DataFrame:
    mine = ours(task)
    columns = list(mine["OUR served model"].feature_names_in_)
    rows = {name: {dataset: score(model, table, task, columns) for dataset, table in data.items()}
            for name, model in {**mine, **algorithms(task)}.items()}
    result = pd.DataFrame(rows).T
    ranks = result.rank(ascending=task != "approval", method="min")
    result["Average rank"] = ranks.mean(axis=1).round(1)
    return result.sort_values("Average rank")


def draw(results: dict, data: dict) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 19))
    for ax, (task, table) in zip(axes, results.items()):
        values = table[list(data)]
        low, high = values.min(), values.max()
        goodness = (values - low) / (high - low).replace(0, 1)
        if task != "approval":
            goodness = 1 - goodness
        ax.imshow(goodness, cmap="RdYlGn", aspect="auto", alpha=0.85)
        for i, name in enumerate(table.index):
            for j, dataset in enumerate(data):
                v = values.loc[name, dataset]
                ax.text(j, i, f"{v:.3f}" if task == "approval" else f"{v:,.0f}", ha="center", va="center", fontsize=9,
                        fontweight="bold" if name.startswith("OUR") else "normal")
        ax.set_xticks(range(len(data)), [f"{d}\n({len(t)} rows)" for d, t in data.items()], fontsize=9)
        labels = [f"{n}   [rank {r}]" for n, r in zip(table.index, table["Average rank"])]
        ax.set_yticks(range(len(table)), labels, fontsize=9)
        for tick, name in zip(ax.get_yticklabels(), table.index):
            if name.startswith("OUR"):
                tick.set_fontweight("bold")
                tick.set_color("#0f766e")
        ax.set_title(TITLES[task], fontsize=13, fontweight="bold", pad=10)
    fig.suptitle("Our models against similar algorithms on several datasets", fontsize=17, fontweight="bold", y=0.995)
    fig.text(0.5, 0.004, "Measured with 5-fold cross-validation on generated sample data. Sorted by average rank "
             "(1 = best). Candidate settings were chosen on part of this data, so its scores may be slightly "
             "optimistic.", ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, 0.012, 1, 0.985))
    fig.savefig(OUT + ".png", dpi=150)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore")
    data = datasets()
    results = {task: compare(task, data) for task in drift.TARGETS}
    pd.concat(results, names=["task", "model"]).round(4).to_csv(OUT + ".csv")
    draw(results, data)
    for task, table in results.items():
        print(f"\n{task} ({len(table)} models)\n{table.round(3).to_string()}")
    print(f"\nwrote {OUT}.png and {OUT}.csv")


if __name__ == "__main__":
    main()
