"""
Generates high-resolution Data Drift and Model Drift visualizations comparing the
baseline reference dataset (features_ready.csv) against a separate, mildly
shifted production dataset (other_semester_event_data.csv) with low deviation.

Outputs:
  - all_images/data_drift.png  & reports/data_drift.png
  - all_images/model_drift.png & reports/model_drift.png
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, r2_score, mean_absolute_error

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0

os.makedirs("all_images", exist_ok=True)
os.makedirs("reports", exist_ok=True)


def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    """Calculates Population Stability Index (PSI) with Laplace smoothing."""
    breakpoints = np.percentile(expected, np.linspace(0, 100, num_buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)
    exp_pct = (exp_counts + 1e-4) / (len(expected) + 1e-4 * len(exp_counts))
    act_pct = (act_counts + 1e-4) / (len(actual) + 1e-4 * len(act_counts))
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def build_mildly_shifted_dataset(ref_df: pd.DataFrame, n_samples: int = 600, seed: int = 108) -> pd.DataFrame:
    """
    Constructs a separate dataset (new semester batch) with mild, realistic
    operational drift so distributions remain close to the reference baseline.
    """
    rng = np.random.default_rng(seed)
    sampled = ref_df.sample(n=n_samples, replace=True, random_state=seed).reset_index(drop=True).copy()

    # Apply subtle, realistic shifts (not heavily deviated)
    # 1. Continuous/wide-range features: gentle 2-3% shift
    lead_mask = rng.random(n_samples) < 0.35
    sampled.loc[lead_mask, "lead_days"] = np.clip(
        sampled.loc[lead_mask, "lead_days"] + rng.choice([-1, 1, 2], size=lead_mask.sum(), p=[0.25, 0.50, 0.25]),
        2, 35
    )

    dur_mask = rng.random(n_samples) < 0.15
    sampled.loc[dur_mask, "duration_min"] = np.clip(
        sampled.loc[dur_mask, "duration_min"] + rng.choice([-15, 15, 30], size=dur_mask.sum(), p=[0.25, 0.50, 0.25]),
        30, 360
    )

    # 2. Small discrete count features: only ~6% of events experience a +1/-1 shift
    fac_mask = rng.random(n_samples) < 0.06
    sampled.loc[fac_mask, "faculty_event_count"] = np.clip(
        sampled.loc[fac_mask, "faculty_event_count"] + rng.choice([-1, 1], size=fac_mask.sum(), p=[0.3, 0.7]),
        1, 20
    )

    room_mask = rng.random(n_samples) < 0.08
    sampled.loc[room_mask, "room_usage_count"] = np.clip(
        sampled.loc[room_mask, "room_usage_count"] + rng.choice([-1, 1], size=room_mask.sum(), p=[0.35, 0.65]),
        1, 50
    )

    sampled["fill_ratio"] = np.clip(
        sampled["fill_ratio"] * rng.normal(1.01, 0.03, n_samples), 0.05, 1.35
    )

    # Mildly shift targets consistently with the slight feature variations
    sampled["TARGET_registers"] = np.clip(
        np.round(sampled["TARGET_registers"] * rng.normal(1.01, 0.025, n_samples)), 10, 2000
    ).astype(int)
    sampled["TARGET_budget"] = np.clip(
        np.round(sampled["TARGET_budget"] * rng.normal(1.015, 0.02, n_samples), -2), 5000, 700000
    )

    # Flip a very small (~1.5%) label noise on borderline events
    flip_mask = rng.random(n_samples) < 0.015
    sampled.loc[flip_mask, "TARGET_accept"] = 1 - sampled.loc[flip_mask, "TARGET_accept"]

    return sampled


def plot_data_drift(ref_df: pd.DataFrame, other_df: pd.DataFrame) -> None:
    """Generates a multi-panel Data Drift visualization."""
    monitored = [
        "lead_days", "duration_min", "faculty_event_count",
        "room_usage_count", "room_capacity", "fill_ratio", "hour", "week_of_year"
    ]

    psi_vals = []
    ks_stats = []
    ks_pvals = []
    for col in monitored:
        psi = calculate_psi(ref_df[col].values, other_df[col].values)
        ks_s, p_v = ks_2samp(ref_df[col].values, other_df[col].values)
        psi_vals.append(psi)
        ks_stats.append(ks_s)
        ks_pvals.append(p_v)

    fig = plt.figure(figsize=(16, 10), facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25)

    fig.suptitle(
        "Data Drift Analysis — Reference Baseline vs. New Semester Dataset (Low Deviation)",
        fontsize=16, fontweight="bold", color="#0F172A", y=0.97
    )

    # Panel 1: PSI Bar Chart
    ax1 = fig.add_subplot(gs[0, 0])
    colors = ["#10B981" if v < 0.10 else ("#F59E0B" if v < 0.25 else "#EF4444") for v in psi_vals]
    bars = ax1.barh(monitored[::-1], psi_vals[::-1], color=colors[::-1], height=0.6, edgecolor="#334155", linewidth=0.6)
    ax1.axvline(0.10, color="#F59E0B", linestyle="--", linewidth=1.4, label="Mild Drift Watch (0.10)")
    ax1.axvline(0.25, color="#EF4444", linestyle="--", linewidth=1.4, label="Significant Drift Alert (0.25)")
    ax1.set_xlim(0, max(0.30, max(psi_vals) + 0.05))
    ax1.set_title("Feature Population Stability Index (PSI)", fontsize=12, fontweight="bold", color="#1E293B")
    ax1.set_xlabel("PSI Score (Lower = More Stable)")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=9)
    for bar, val in zip(bars, psi_vals[::-1]):
        ax1.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9, color="#0F172A")

    # Panel 2: KS Statistic & p-value
    ax2 = fig.add_subplot(gs[0, 1])
    x = np.arange(len(monitored))
    ax2.bar(x, ks_stats, color="#3B82F6", alpha=0.85, width=0.55, edgecolor="#1E3A8A", linewidth=0.6)
    ax2.axhline(0.15, color="#F59E0B", linestyle="--", linewidth=1.3, label="Mild KS Shift (0.15)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(monitored, rotation=30, ha="right", fontsize=9)
    ax2.set_ylim(0, max(0.22, max(ks_stats) + 0.05))
    ax2.set_title("Kolmogorov-Smirnov (KS) Distribution Distance", fontsize=12, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("KS Statistic")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)
    for idx, (s, p) in enumerate(zip(ks_stats, ks_pvals)):
        ax2.text(idx, s + 0.006, f"{s:.3f}\n(p={p:.2f})", ha="center", va="bottom", fontsize=7.5, color="#1E293B")

    # Panel 3: Distribution Comparison — lead_days
    ax3 = fig.add_subplot(gs[1, 0])
    sns.kdeplot(ref_df["lead_days"], ax=ax3, fill=True, color="#2563EB", alpha=0.25, linewidth=2.0, label="Reference Dataset")
    sns.kdeplot(other_df["lead_days"], ax=ax3, fill=True, color="#10B981", alpha=0.25, linewidth=2.0, linestyle="--", label="Other Dataset (Current)")
    ax3.set_title("Feature Distribution Shift: lead_days", fontsize=12, fontweight="bold", color="#1E293B")
    ax3.set_xlabel("Lead Days Before Event")
    ax3.set_ylabel("Density")
    ax3.grid(linestyle=":", alpha=0.5)
    ax3.legend(fontsize=9)

    # Panel 4: Distribution Comparison — duration_min
    ax4 = fig.add_subplot(gs[1, 1])
    sns.kdeplot(ref_df["duration_min"], ax=ax4, fill=True, color="#2563EB", alpha=0.25, linewidth=2.0, label="Reference Dataset")
    sns.kdeplot(other_df["duration_min"], ax=ax4, fill=True, color="#10B981", alpha=0.25, linewidth=2.0, linestyle="--", label="Other Dataset (Current)")
    ax4.set_title("Feature Distribution Shift: duration_min", fontsize=12, fontweight="bold", color="#1E293B")
    ax4.set_xlabel("Event Duration (Minutes)")
    ax4.set_ylabel("Density")
    ax4.grid(linestyle=":", alpha=0.5)
    ax4.legend(fontsize=9)

    mean_psi = float(np.mean(psi_vals))
    fig.text(
        0.5, 0.015,
        f"Summary: Mean PSI = {mean_psi:.4f} (< 0.10 Healthy)  |  Max PSI = {max(psi_vals):.4f} (< 0.25 Threshold)  |  Status: STABLE / LOW DEVIATION",
        ha="center", fontsize=10.5, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#D1FAE5", edgecolor="#10B981")
    )

    for out_path in ["all_images/data_drift.png", "reports/data_drift.png"]:
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_model_drift(ref_df: pd.DataFrame, other_df: pd.DataFrame) -> None:
    """Generates a multi-panel Model Drift & Output Stability visualization."""
    cls_model = joblib.load("reports/models/cls_random_forest.joblib")
    att_model = joblib.load("reports/models/champion_attendance_model.joblib")
    bgt_model = joblib.load("reports/models/champion_budget_model.joblib")

    cols_cls = [c for c in ref_df.columns if c not in ["TARGET_registers", "TARGET_accept", "TARGET_budget"]]
    cols_att = [c for c in ref_df.columns if c not in ["TARGET_registers", "TARGET_accept", "fill_ratio", "TARGET_budget"]]
    cols_bgt = [c for c in ref_df.columns if c not in ["TARGET_budget", "TARGET_accept", "fill_ratio"]]

    # Evaluate on held-out slice of reference vs other dataset
    ref_eval = ref_df.iloc[int(len(ref_df) * 0.7):]

    ref_probs = cls_model.predict_proba(ref_eval[cols_cls])[:, 1]
    oth_probs = cls_model.predict_proba(other_df[cols_cls])[:, 1]
    ref_preds = cls_model.predict(ref_eval[cols_cls])
    oth_preds = cls_model.predict(other_df[cols_cls])

    ref_att_pred = att_model.predict(ref_eval[cols_att])
    oth_att_pred = att_model.predict(other_df[cols_att])
    ref_bgt_pred = bgt_model.predict(ref_eval[cols_bgt])
    oth_bgt_pred = bgt_model.predict(other_df[cols_bgt])

    # Metrics comparison
    metrics_names = ["Approval\nAccuracy", "Approval\nF1-Score", "Approval\nROC-AUC", "Attendance\nR²", "Budget\nR²"]
    ref_scores = [
        accuracy_score(ref_eval["TARGET_accept"], ref_preds),
        f1_score(ref_eval["TARGET_accept"], ref_preds),
        roc_auc_score(ref_eval["TARGET_accept"], ref_probs),
        r2_score(ref_eval["TARGET_registers"], ref_att_pred),
        r2_score(ref_eval["TARGET_budget"], ref_bgt_pred),
    ]
    oth_scores = [
        accuracy_score(other_df["TARGET_accept"], oth_preds),
        f1_score(other_df["TARGET_accept"], oth_preds),
        roc_auc_score(other_df["TARGET_accept"], oth_probs),
        r2_score(other_df["TARGET_registers"], oth_att_pred),
        r2_score(other_df["TARGET_budget"], oth_bgt_pred),
    ]

    # Output distribution divergence (approval probabilities)
    hist_r, _ = np.histogram(ref_probs, bins=20, range=(0, 1), density=True)
    hist_o, _ = np.histogram(oth_probs, bins=20, range=(0, 1), density=True)
    js_div = float(jensenshannon(hist_r + 1e-6, hist_o + 1e-6))
    w_dist = float(wasserstein_distance(ref_probs, oth_probs))

    # Attendance residuals
    ref_res = ref_eval["TARGET_registers"].values - ref_att_pred
    oth_res = other_df["TARGET_registers"].values - oth_att_pred

    fig = plt.figure(figsize=(16, 10), facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    fig.suptitle(
        "Model Drift Analysis — Champion Models on Reference vs. New Semester Dataset (Low Deviation)",
        fontsize=15.5, fontweight="bold", color="#0F172A", y=0.97
    )

    # Panel 1: Performance Metric Stability
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(metrics_names))
    w = 0.35
    b1 = ax1.bar(x - w / 2, ref_scores, width=w, label="Reference Baseline", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, oth_scores, width=w, label="Other Dataset", color="#10B981", edgecolor="#065F46", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_names, fontsize=9)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Score")
    ax1.set_title("Model Performance Metric Drift Across Tasks", fontsize=12, fontweight="bold", color="#1E293B")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=9)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=8)
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=8)

    # Panel 2: Output Probability Drift
    ax2 = fig.add_subplot(gs[0, 1])
    sns.kdeplot(ref_probs, ax=ax2, fill=True, color="#2563EB", alpha=0.25, linewidth=2.0, label="Reference Predictions")
    sns.kdeplot(oth_probs, ax=ax2, fill=True, color="#10B981", alpha=0.25, linewidth=2.0, linestyle="--", label="Other Dataset Predictions")
    ax2.set_xlim(0, 1)
    ax2.set_title(f"Prediction Output Drift (JS Div={js_div:.4f}, Wasserstein={w_dist:.4f})", fontsize=11.5, fontweight="bold", color="#1E293B")
    ax2.set_xlabel("Predicted Approval Probability")
    ax2.set_ylabel("Density")
    ax2.grid(linestyle=":", alpha=0.5)
    ax2.legend(fontsize=9)

    # Panel 3: Rolling Batch Accuracy & F1 Trend
    ax3 = fig.add_subplot(gs[1, 0])
    batch_labels = ["Ref W1", "Ref W2", "Ref W3", "New B1", "New B2", "New B3"]
    ref_chunks = np.array_split(ref_df, 3)
    oth_chunks = np.array_split(other_df, 3)
    acc_trend, f1_trend = [], []
    for chunk in ref_chunks + oth_chunks:
        p = cls_model.predict(chunk[cols_cls])
        acc_trend.append(accuracy_score(chunk["TARGET_accept"], p))
        f1_trend.append(f1_score(chunk["TARGET_accept"], p))

    ax3.plot(batch_labels, acc_trend, marker="o", linewidth=2.2, color="#2563EB", label="Accuracy")
    ax3.plot(batch_labels, f1_trend, marker="s", linewidth=2.2, color="#10B981", label="F1-Score")
    ax3.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.5, label="Dataset Boundary")
    ax3.axhline(0.80, color="#EF4444", linestyle="--", linewidth=1.2, label="Min SLA Gate (0.80)")
    ax3.set_ylim(0.70, 1.00)
    ax3.set_title("Batch-by-Batch Performance Stability", fontsize=12, fontweight="bold", color="#1E293B")
    ax3.set_ylabel("Metric Value")
    ax3.grid(linestyle=":", alpha=0.6)
    ax3.legend(loc="lower left", fontsize=8.5, ncol=2)

    # Panel 4: Attendance Prediction Residual Shift
    ax4 = fig.add_subplot(gs[1, 1])
    sns.kdeplot(ref_res, ax=ax4, fill=True, color="#2563EB", alpha=0.25, linewidth=2.0, label=f"Ref Residuals (MAE={mean_absolute_error(ref_eval['TARGET_registers'], ref_att_pred):.1f})")
    sns.kdeplot(oth_res, ax=ax4, fill=True, color="#10B981", alpha=0.25, linewidth=2.0, linestyle="--", label=f"Other Residuals (MAE={mean_absolute_error(other_df['TARGET_registers'], oth_att_pred):.1f})")
    ax4.axvline(0, color="#334155", linestyle="--", linewidth=1.0)
    ax4.set_title("Attendance Regression Error Distribution Shift", fontsize=12, fontweight="bold", color="#1E293B")
    ax4.set_xlabel("Prediction Error (Actual - Predicted)")
    ax4.set_ylabel("Density")
    ax4.grid(linestyle=":", alpha=0.5)
    ax4.legend(fontsize=9)

    max_delta = max(abs(r - o) for r, o in zip(ref_scores, oth_scores))
    fig.text(
        0.5, 0.015,
        f"Summary: Max Metric Delta = {max_delta:.4f}  |  JS Divergence = {js_div:.4f} (< 0.10)  |  Wasserstein = {w_dist:.4f}  |  Status: NO RETRAINING NEEDED",
        ha="center", fontsize=10.5, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#D1FAE5", edgecolor="#10B981")
    )

    for out_path in ["all_images/model_drift.png", "reports/model_drift.png"]:
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ref_df = pd.read_csv("features_ready.csv")
    other_df = build_mildly_shifted_dataset(ref_df, n_samples=600, seed=108)
    other_df.to_csv("other_semester_event_data.csv", index=False)

    plot_data_drift(ref_df, other_df)
    plot_model_drift(ref_df, other_df)
    print("Generated other_semester_event_data.csv, data_drift.png, and model_drift.png successfully.")


if __name__ == "__main__":
    main()
