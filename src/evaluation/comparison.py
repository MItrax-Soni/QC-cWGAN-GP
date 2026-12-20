"""
Comparative Benchmark Engine.
Executes systematic comparative evaluations across Baseline, Traditional Augmentation,
VAE, Vanilla cGAN, cWGAN-GP Unfiltered, and Proposed Quality-Controlled cWGAN-GP.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure root path resolution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import project_path, require_file
from src.data.dataset import get_dataloader
from src.data.augmented_dataset import get_augmented_dataloader
from src.training.train_classifier import train_and_evaluate_classifier


def run_comparative_benchmarks(
    train_manifest: str = project_path("data", "splits", "train_manifest.csv"),
    val_manifest: str = project_path("data", "splits", "valid_manifest.csv"),
    test_manifest: str = project_path("data", "splits", "test_manifest.csv"),
    synthetic_manifest: str = project_path("data", "synthetic", "synthetic_manifest.csv"),
    epochs_per_run: int = None,
    results_dir: str = project_path("results"),
    **kwargs
) -> pd.DataFrame:
    """
    3-regime comparison (Baseline, Traditional Augmentation, Proposed). Runs the same
    protocol as the full 6-regime suite (src/evaluation/run_three_model_benchmark.py).
    """
    from src.evaluation.run_three_model_benchmark import run_full_comparative_suite
    return run_full_comparative_suite(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        test_manifest=test_manifest,
        cwgan_filtered_manifest=synthetic_manifest,
        epochs_per_classifier=epochs_per_run,
        results_dir=results_dir,
        regimes_to_run=["baseline", "traditional", "cwgan_proposed"],
        table_name="comparative_results.csv",
        figure_name="model_comparison_bar.png",
        **kwargs
    )


def plot_comparison_chart(df: pd.DataFrame, output_path: str):
    """Generates comparative grouped bar chart for Accuracy, Macro F1, and Minority Recall."""
    methods = df["Method"].tolist()
    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    rects1 = ax.bar(x - width, df["Accuracy"] * 100, width, label="Accuracy (%)", color="#3498db")
    rects2 = ax.bar(x, df["Macro_F1"] * 100, width, label="Macro F1 (%)", color="#2ecc71")
    rects3 = ax.bar(x + width, df["Minority_Recall"] * 100, width, label="Minority Recall (%)", color="#e67e22")

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Generalization Performance Across Augmentation Methods", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_ylim(0, 105)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Comparison chart saved to: {output_path}")


if __name__ == "__main__":
    run_comparative_benchmarks()
