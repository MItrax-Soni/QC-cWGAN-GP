"""
Comprehensive 3-Architecture Benchmark Runner.
Trains and evaluates downstream ResNet-18 classifiers across all 6 augmentation regimes
specified in Table 5.1 of the research project report:
1. Baseline (No Augmentation)
2. Traditional Augmentation (Flips + Jitter)
3. VAE-based Augmentation
4. Vanilla cGAN Augmentation
5. cWGAN-GP (Unfiltered)
6. Proposed Adaptive Quality-Controlled cWGAN-GP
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


def run_full_comparative_suite(
    train_manifest: str = project_path("data", "splits", "train_manifest.csv"),
    val_manifest: str = project_path("data", "splits", "valid_manifest.csv"),
    test_manifest: str = project_path("data", "splits", "test_manifest.csv"),
    vae_manifest: str = project_path("data", "synthetic_vae", "synthetic_manifest.csv"),
    cgan_manifest: str = project_path("data", "synthetic_cgan", "synthetic_manifest.csv"),
    cwgan_raw_manifest: str = project_path("data", "synthetic_cwgan_unfiltered", "synthetic_manifest.csv"),
    cwgan_filtered_manifest: str = project_path("data", "synthetic", "synthetic_manifest.csv"),
    epochs_per_classifier: int = None,
    results_dir: str = project_path("results"),
    train_cache: str = None,
    val_cache: str = None,
    test_cache: str = None,
    seeds: list = None,
    batch_size: int = None,
    num_workers: int = 0,
    regimes_to_run: list = None,
    table_name: str = "three_architecture_comparison.csv",
    figure_name: str = "architecture_accuracy_comparison.png",
    time_budget_hours: float = None,
    include_ablation: bool = False,
    ablation_dir: str = project_path("data", "synthetic_ablation"),
    resume: bool = False
) -> pd.DataFrame:
    """
    Executes all 6 classifier benchmarks and generates the complete Table 5.1 report.

    Design (so each comparison isolates one factor):
      - Every regime is evaluated on identical validation/test data with the same preprocessing.
      - Regimes 3-6 all use traditional augmentation, so each is compared against regime 2
        and differs from it only by the synthetic images added.
      - Regimes 3-6 add the same number of synthetic images per minority class
        (filtering.target_per_class in config.yaml).
      - Each regime is trained with every seed in `seeds`; mean and std are reported.
    """
    from src.data.augmented_dataset import get_eval_dataloader
    from src.utils.config import load_config

    cfg = load_config()
    seeds = seeds or cfg["classifier"].get("seeds", [42])
    batch_size = batch_size or cfg["classifier"]["batch_size"]
    os.makedirs(os.path.join(results_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "figures"), exist_ok=True)

    val_loader = get_eval_dataloader(val_manifest if not val_cache else None, val_cache, num_workers=num_workers)
    test_loader = get_eval_dataloader(test_manifest if not test_cache else None, test_cache, num_workers=num_workers)

    regimes = [
        ("No Augmentation (Baseline)", None, False, "baseline"),
        ("Traditional Augmentation", None, True, "traditional"),
        ("VAE-based Augmentation", vae_manifest, True, "vae"),
        ("Vanilla cGAN Augmentation", cgan_manifest, True, "cgan"),
        ("cWGAN-GP (No Filtering)", cwgan_raw_manifest, True, "cwgan_raw"),
        ("cWGAN-GP + Quality Filter (Proposed)", cwgan_filtered_manifest, True, "cwgan_proposed")
    ]
    if include_ablation:
        # Same-size synthetic sets that differ only in which filter stages were applied.
        regimes += [
            ("Ablation: Stage 1 only", os.path.join(ablation_dir, "stage1", "synthetic_manifest.csv"), True, "abl_stage1"),
            ("Ablation: Stages 1+2", os.path.join(ablation_dir, "stage12", "synthetic_manifest.csv"), True, "abl_stage12"),
            ("Ablation: Stages 1+2+3", os.path.join(ablation_dir, "stage123", "synthetic_manifest.csv"), True, "abl_stage123"),
        ]
    if regimes_to_run:
        regimes = [r for r in regimes if r[3] in regimes_to_run]

    import time
    runs_csv = os.path.join(results_dir, "tables", "benchmark_runs_per_seed.csv")
    runs = []
    if resume and os.path.isfile(runs_csv):
        # Keep runs finished by an earlier (time-budget-limited) session; skip them below.
        runs = pd.read_csv(runs_csv).to_dict(orient="records")
        print(f"[RESUME] {len(runs)} finished runs loaded from {runs_csv}")
    done = {(r["Tag"], int(r["Seed"])) for r in runs}
    n_new = 0
    suite_start = time.time()
    for name, syn_path, trad_aug, exp_tag in regimes:
        todo = [s for s in seeds if (exp_tag, int(s)) not in done]
        if not todo:
            continue
        use_syn = require_file(syn_path, f"Synthetic manifest for '{name}'") if syn_path else None
        for seed in todo:
            if time_budget_hours is not None and n_new:
                elapsed = time.time() - suite_start
                if elapsed + 1.3 * elapsed / n_new > time_budget_hours * 3600:
                    print(f"[TIME BUDGET] Skipping {name} seed {seed} and later runs "
                          f"({elapsed / 3600:.2f}h used of {time_budget_hours}h).")
                    break
            print(f"\n=======================================================")
            print(f"Executing Benchmark: {name} | seed {seed}")
            print(f"=======================================================")

            train_loader = get_augmented_dataloader(
                real_manifest_path=None if train_cache else train_manifest,
                synthetic_manifest_path=use_syn,
                batch_size=batch_size,
                shuffle=True,
                is_train=trad_aug,
                real_cache_path=train_cache,
                num_workers=num_workers
            )
            res = train_and_evaluate_classifier(
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                experiment_name=f"{exp_tag}_seed{seed}",
                epochs=epochs_per_classifier,
                seed=seed,
                save_dir=results_dir
            )
            runs.append({
                "Model": name,
                "Tag": exp_tag,
                "Seed": seed,
                "Synthetic Images": train_loader.dataset.syn_len,
                "Best Epoch": res["best_epoch"],
                "Accuracy (%)": res["accuracy"] * 100,
                "Macro F1 (%)": res["macro_f1"] * 100,
                "Minority Recall (%)": res["minority_recall"] * 100,
                "Contempt Recall (%)": res["per_class_recall"]["contempt"] * 100,
                "Sleepy Recall (%)": res["per_class_recall"]["sleepy"] * 100,
            })
            n_new += 1
            pd.DataFrame(runs).round(2).to_csv(runs_csv, index=False)

    runs_df = pd.DataFrame(runs)
    metric_cols = ["Accuracy (%)", "Macro F1 (%)", "Minority Recall (%)", "Contempt Recall (%)", "Sleepy Recall (%)"]
    agg = runs_df.groupby(["Model", "Tag"], sort=False).agg(
        **{"Seeds": ("Seed", "count"), "Synthetic Images": ("Synthetic Images", "first")},
        **{c: (c, "mean") for c in metric_cols},
        **{c.replace(" (%)", " Std"): (c, "std") for c in metric_cols},
    ).reset_index().round(2)

    table_path = os.path.join(results_dir, "tables", table_name)
    agg.drop(columns=["Tag"]).to_csv(table_path, index=False)
    print(f"\n[REPORT TABLE 5.1 SAVED] -> {table_path}\n")
    print(agg.to_string())

    plot_six_regime_comparison(agg, os.path.join(results_dir, "figures", figure_name))
    return agg


def plot_six_regime_comparison(df: pd.DataFrame, output_path: str):
    """Plots comparative grouped bar chart for all 6 augmentation regimes."""
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)

    def err(col):
        std_col = col.replace(" (%)", " Std")
        return df[std_col].fillna(0).values if std_col in df else None

    rects1 = ax.bar(x - width, df["Accuracy (%)"], width, yerr=err("Accuracy (%)"), capsize=3, label="Accuracy (%)", color="#3498db")
    rects2 = ax.bar(x, df["Macro F1 (%)"], width, yerr=err("Macro F1 (%)"), capsize=3, label="Macro F1 (%)", color="#2ecc71")
    rects3 = ax.bar(x + width, df["Minority Recall (%)"], width, yerr=err("Minority Recall (%)"), capsize=3, label="Minority Recall (%)", color="#e67e22")

    ax.set_ylabel("Metric Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Downstream Classification Generalization (Table 5.1 Benchmark Replication)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, fontweight="bold", rotation=15, ha="right")
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_ylim(0, 105)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"6-regime comparison chart saved to: {output_path}")


if __name__ == "__main__":
    run_full_comparative_suite()
