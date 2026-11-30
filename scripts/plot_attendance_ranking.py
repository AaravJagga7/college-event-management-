#!/usr/bin/env python
"""
One-slide chart of the attendance comparison (every model, measured scores) and add it to Aim.

  python scripts/compare_many_models.py && python scripts/plot_attendance_ranking.py
"""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

OUT = os.path.join("docs", "attendance_ranking.png")


def main() -> None:
    from aim import Image, Repo, Run

    results = pd.read_csv(os.path.join("docs", "model_comparison.csv"))
    rows = results[results["task"] == "attendance"].dropna(axis=1, how="all")
    datasets = [c for c in rows.columns if c not in ("task", "model", "Average rank")]
    rows = rows.assign(error=rows[datasets].mean(axis=1)).sort_values("error")
    names = rows["model"].str.replace("OUR candidate", "OUR model (candidate)")
    colours = ["#0d9488" if n.startswith("OUR") else "#cbd5e1" for n in names]
    figure, ax = plt.subplots(figsize=(13, 7.5))
    bars = ax.barh(names, rows["error"], color=colours)
    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)
    ax.invert_yaxis()
    for tick in ax.get_yticklabels():
        if tick.get_text().startswith("OUR"):
            tick.set_fontweight("bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Mean error in students, averaged over the datasets (lower is better)")
    figure.suptitle(f"Attendance forecast: {len(rows)} models on {len(datasets)} datasets", fontsize=17, fontweight="bold")
    figure.text(0.5, 0.012, f"Datasets: {', '.join(datasets)}. Measured with 5-fold cross-validation on generated sample data.\n"
                "The candidate is not yet the served model; its settings were chosen on part of this data.",
                ha="center", fontsize=9, color="#475569")
    figure.tight_layout(rect=(0, 0.06, 1, 0.97))
    figure.savefig(OUT, dpi=160)
    plt.close(figure)
    path = os.getenv("AIM_REPO", ".aim")
    repo = Repo.from_path(path)
    old = [r.hash for r in repo.iter_runs()                              # replace the picture from an earlier run
           if r.experiment == "model-comparison" and r.name == "attendance ranking picture"]
    if old:
        repo.delete_runs(old)
    run = Run(repo=path, experiment="model-comparison", system_tracking_interval=None,
              log_system_params=False)
    run.name = "attendance ranking picture"
    run["note"] = "Every score is measured; see docs/model_comparison.csv."
    run.track(Image(OUT, caption="Attendance: all models"), name="attendance_ranking", step=0)
    run.close()
    print(rows[["model", "error"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
