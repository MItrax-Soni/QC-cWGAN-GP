"""
Ablation Study Engine.
Measures the contribution of each filtering stage with the downstream classifier.

Every row adds the same number of cWGAN-GP images per minority class to the real training
data (with traditional augmentation); rows differ only in which filter stages selected them:
  1. No filtering (random raw samples)
  2. Stage 1 only (critic score)
  3. Stages 1+2 (+ feature-space similarity)
  4. Stages 1+2+3 (+ perceptual-hash duplicates)
  5. All 4 stages (+ diversity selection) = proposed

Classifier metrics come from the benchmark runs (results/tables/benchmark_runs_per_seed.csv,
produced by run_full_comparative_suite(include_ablation=True)); retention counts come from
results/tables/filtering_statistics.csv.
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import project_path

ABLATION_ROWS = [
    ("cwgan_raw", "No Filtering (Raw Generated)", "Candidates"),
    ("abl_stage1", "Stage 1 (Critic Filter Only)", "Critic_Accepted"),
    ("abl_stage12", "Stages 1+2 (+ Similarity)", "Similarity_Accepted"),
    ("abl_stage123", "Stages 1+2+3 (+ pHash Unique)", "Unique_Samples"),
    ("cwgan_proposed", "All 4 Stages (Proposed)", "Final_Accepted"),
]
METRICS = ["Accuracy (%)", "Macro F1 (%)", "Minority Recall (%)", "Contempt Recall (%)", "Sleepy Recall (%)"]


def generate_ablation_summary(
    filtering_stats_path: str = project_path("results", "tables", "filtering_statistics.csv"),
    runs_path: str = project_path("results", "tables", "benchmark_runs_per_seed.csv"),
    output_table_path: str = project_path("results", "tables", "ablation_results.csv"),
    output_fig_path: str = project_path("results", "figures", "ablation_study_chart.png")
) -> pd.DataFrame:
    for path, hint in [(filtering_stats_path, "python main.py --mode filter"),
                       (runs_path, "the benchmark with include_ablation=True")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Run {hint} first.")

    f_df = pd.read_csv(filtering_stats_path)
    runs = pd.read_csv(runs_path)
    total_candidates = int(f_df["Candidates"].sum())

    rows = []
    for tag, label, stat_col in ABLATION_ROWS:
        r = runs[runs["Tag"] == tag]
        if r.empty:
            raise ValueError(f"No benchmark runs for '{tag}' in {runs_path}.")
        survivors = int(f_df[stat_col].sum())
        row = {
            "Ablation_Setting": label,
            "Stage_Survivors": survivors,
            "Survival_Rate (%)": round(100 * survivors / total_candidates, 1),
            "Synthetic_Images_Used": int(r["Synthetic Images"].iloc[0]),
            "Seeds": len(r),
        }
        for m in METRICS:
            row[m] = round(r[m].mean(), 2)
            row[m.replace(" (%)", " Std")] = round(r[m].std(), 2) if len(r) > 1 else 0.0
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_table_path), exist_ok=True)
    df.to_csv(output_table_path, index=False)
    print(f"Ablation table saved to: {output_table_path}")
    print(df.to_string())

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    x = range(len(df))
    for i, (m, color) in enumerate([("Macro F1 (%)", "#2ecc71"), ("Minority Recall (%)", "#e67e22")]):
        ax.errorbar([v + (i - 0.5) * 0.1 for v in x], df[m], yerr=df[m.replace(" (%)", " Std")],
                    marker="o", capsize=4, label=m, color=color)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["Ablation_Setting"], rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score (%) - mean and std over seeds")
    ax.set_title("Filtering ablation: same number of synthetic images, different filter stages")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_fig_path), exist_ok=True)
    plt.savefig(output_fig_path, bbox_inches="tight")
    plt.close()
    print(f"Ablation chart saved to: {output_fig_path}")
    return df


if __name__ == "__main__":
    generate_ablation_summary()
