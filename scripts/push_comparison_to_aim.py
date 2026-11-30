#!/usr/bin/env python
"""
Record the model comparison (docs/model_comparison.csv and .png) in Aim, experiment "model-comparison".

  python scripts/compare_many_models.py && python scripts/push_comparison_to_aim.py

One run per task and model: its score on every dataset and its average rank. One extra run holds the picture.
Running it again replaces the experiment's runs.
"""
import os

import pandas as pd

EXPERIMENT = "model-comparison"
REPO = os.getenv("AIM_REPO", ".aim")
METRIC = {"approval": "roc_auc", "attendance": "mean_error_students", "budget": "mean_error_rupees"}


def main() -> None:
    from aim import Image, Repo, Run

    results = pd.read_csv(os.path.join("docs", "model_comparison.csv"))
    repo = Repo.from_path(REPO)
    old = [run.hash for run in repo.iter_runs() if run.experiment == EXPERIMENT]
    if old:
        repo.delete_runs(old)
    datasets = [c for c in results.columns if c not in ("task", "model", "Average rank")]
    for row in results.to_dict("records"):
        run = Run(repo=REPO, experiment=EXPERIMENT, system_tracking_interval=None, log_system_params=False)
        run.name = f"{row['task']} | {row['model']}"
        run["task"], run["model"], run["ours"] = row["task"], row["model"], row["model"].startswith("OUR")
        run["datasets"] = datasets
        run["average_rank"] = float(row["Average rank"])
        for step, dataset in enumerate(datasets):
            run.track(float(row[dataset]), name=METRIC[row["task"]], step=step, context={"dataset": dataset})
        run.track(float(row["Average rank"]), name="average_rank", step=0, context={"task": row["task"]})
        run.close()
    summary = Run(repo=REPO, experiment=EXPERIMENT, system_tracking_interval=None, log_system_params=False)
    summary.name = "comparison picture"
    summary["note"] = "5-fold cross-validation on generated sample data; every score is measured."
    summary.track(Image(os.path.join("docs", "model_comparison.png"), caption="All models, all datasets"),
                  name="model_comparison", step=0)
    summary.close()
    print(f"pushed {len(results) + 1} runs to Aim experiment '{EXPERIMENT}' (removed {len(old)} older runs)")


if __name__ == "__main__":
    main()
