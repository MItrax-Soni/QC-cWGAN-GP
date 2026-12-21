"""
Render the result CSVs as Markdown tables (mean ± std over seeds) for README.md and
IMPLEMENTATION_STATUS.md, so the documents are generated from the measured results and never
typed by hand.

    python -m src.evaluation.report_tables            # prints all tables
    python -m src.evaluation.report_tables --out results/reports/results_tables.md
"""

import argparse
import os

import pandas as pd

from src.utils.paths import project_path

TABLES = project_path("results", "tables")
METRICS = ["Accuracy", "Macro F1", "Minority Recall", "Contempt Recall", "Sleepy Recall"]


def _pm(mean, std):
    return f"{mean:.2f}" if pd.isna(std) else f"{mean:.2f} ± {std:.2f}"


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def benchmark_table(path=os.path.join(TABLES, "three_architecture_comparison.csv")) -> str:
    df = pd.read_csv(path)
    out = pd.DataFrame({"Regime": df["Model"], "Seeds": df["Seeds"], "Synthetic imgs": df["Synthetic Images"]})
    for m in METRICS:
        out[f"{m} (%)"] = [_pm(a, b) for a, b in zip(df[f"{m} (%)"], df.get(f"{m} Std", pd.Series([float('nan')] * len(df))))]
    return _md(out)


def ablation_table(path=os.path.join(TABLES, "ablation_results.csv")) -> str:
    df = pd.read_csv(path)
    out = pd.DataFrame({"Setting": df["Ablation_Setting"], "Stage survivors": df["Stage_Survivors"],
                        "Survival (%)": df["Survival_Rate (%)"], "Synthetic imgs": df["Synthetic_Images_Used"],
                        "Seeds": df["Seeds"]})
    for m in ["Accuracy", "Macro F1", "Minority Recall"]:
        if f"{m} (%)" in df:
            out[f"{m} (%)"] = [_pm(a, b) for a, b in zip(df[f"{m} (%)"], df[f"{m} Std"])]
    return _md(out)


def filtering_table(path=os.path.join(TABLES, "filtering_statistics.csv")) -> str:
    return _md(pd.read_csv(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    parts = []
    for title, fn in [("Benchmark (mean ± std over seeds)", benchmark_table),
                      ("Filtering statistics", filtering_table),
                      ("Classifier-based ablation", ablation_table)]:
        try:
            parts.append(f"### {title}\n\n{fn()}\n")
        except FileNotFoundError as e:
            parts.append(f"### {title}\n\n_not available: {e.filename}_\n")
    text = "\n".join(parts)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
