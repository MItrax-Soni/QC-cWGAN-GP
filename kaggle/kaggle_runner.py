"""
Kaggle GPU runner for the full pipeline (pushed as a Kaggle script kernel; see kaggle/README.md).

Attached inputs:
  - dataset  aklimarimi/8-facial-expressions-for-yolo   (raw images + YOLO labels)
  - dataset  <user>/qc-cwgan-gp-code                     (this repository's code)
  - optional outputs of previous runs (kernel_sources)   (face caches, experiments, synthetic data)

Everything persistent is written under /kaggle/working (the kernel's output), so the next
run can attach this run's output and resume. Stages run in order within one time budget.
"""

import os
import sys
import glob
import json
import shutil
import time
import zipfile

# ---- Run settings (edited per push) -------------------------------------------------
STAGES = ["wgan"]               # any of: wgan, vae, cgan, synth, bench
WGAN_EXPERIMENT = "cwgan_gp_full"
WGAN_EPOCHS = 2
VAE_EPOCHS = 100
CGAN_EPOCHS = 100
GEN_BATCH_SIZE = 64             # generative models (config.yaml training.batch_size)
TIME_BUDGET_HOURS = 11.0        # whole kernel, leaving margin under Kaggle's 12h limit
NUM_WORKERS = 4
BENCH_REGIMES = None            # None = all six regimes
# -------------------------------------------------------------------------------------

T0 = time.time()
INPUT = "/kaggle/input"
WORK = "/kaggle/working"
CODE_DIR = os.path.join(WORK, "GAN")
CACHE_DIR = os.path.join(WORK, "cache")


def remaining_hours() -> float:
    return TIME_BUDGET_HOURS - (time.time() - T0) / 3600


def find(pattern, what):
    hits = sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))
    print(f"[find] {what}: {hits[:3]}{' ...' if len(hits) > 3 else ''}")
    return hits


# 1. Dataset root: the folder that contains "9 Facial Expressions you need/"
ds_hits = [h for h in find("9 Facial Expressions you need", "dataset folder") if os.path.isdir(h)]
if not ds_hits:
    sys.exit("Dataset folder '9 Facial Expressions you need' not found under /kaggle/input")
DATASET_ROOT = os.path.dirname(ds_hits[0])

# 2. Code: from the code dataset (a folder with main.py + src/, or code.zip). Previous-run
#    outputs also contain GAN/main.py, so prefer the code dataset explicitly.
if not os.path.isdir(CODE_DIR):
    zips = [z for z in find("code.zip", "code archive")]
    mains = [m for m in find("main.py", "code main.py")
             if os.path.isdir(os.path.join(os.path.dirname(m), "src")) and "qc-cwgan-gp-code" in m]
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(CODE_DIR)
    elif mains:
        shutil.copytree(os.path.dirname(mains[0]), CODE_DIR)
    else:
        sys.exit("Project code not found under /kaggle/input")
sys.path.insert(0, CODE_DIR)
os.chdir(CODE_DIR)
os.environ["GAN_DATASET_ZIP"] = DATASET_ROOT

import torch  # noqa: E402
from src.data.face_cache import build_face_cache  # noqa: E402

print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")


def split_path(split):
    return os.path.join(CODE_DIR, "data", "splits", f"{split}_manifest.csv")


def cache_path(split):
    return os.path.join(CACHE_DIR, f"{split}_64.npz")


# 3. Face caches: reuse from a previous run's output if attached, else build.
os.makedirs(CACHE_DIR, exist_ok=True)
for split in ["train", "valid", "test"]:
    out = cache_path(split)
    if os.path.exists(out):
        continue
    prev = find(f"{split}_64.npz", f"previous {split} cache")
    if prev:
        shutil.copy(prev[0], out)
    else:
        build_face_cache(split_path(split), out, source=DATASET_ROOT, num_workers=os.cpu_count())
print(f"[timing] caches ready after {time.time() - T0:.0f}s")

# 4. Restore previous experiments and synthetic data from attached run outputs.
def completed_epochs(exp_dir):
    """Rows in metrics.csv = completed epochs (0 if no checkpoint)."""
    if not os.path.isfile(os.path.join(exp_dir, "checkpoints", "latest.pt")):
        return 0
    try:
        with open(os.path.join(exp_dir, "metrics.csv")) as f:
            return max(sum(1 for _ in f) - 1, 0)
    except OSError:
        return 0


# Several attached runs may hold copies of the same experiment (a run copies what it restored
# into its own output); restore the most-trained copy of each.
best = {}
for prev_exp in find(os.path.join("GAN", "experiments", "*"), "previous experiments"):
    if os.path.isdir(prev_exp):
        name, n_ep = os.path.basename(prev_exp), completed_epochs(prev_exp)
        if n_ep > 0 and n_ep > best.get(name, ("", 0))[1]:
            best[name] = (prev_exp, n_ep)
for name, (src, n_ep) in best.items():
    dst = os.path.join(CODE_DIR, "experiments", name)
    if completed_epochs(dst) < n_ep:
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print(f"[resume] restored {name} ({n_ep} epochs) from {src}")
for prev_syn in find(os.path.join("GAN", "data", "synthetic*"), "previous synthetic data"):
    dst = os.path.join(CODE_DIR, "data", os.path.basename(prev_syn))
    if os.path.isdir(prev_syn) and not os.path.exists(dst):
        shutil.copytree(prev_syn, dst)
        print(f"[resume] restored data/{os.path.basename(prev_syn)}")
for prev_zip in find("synthetic_data.zip", "previous synthetic data archive"):
    with zipfile.ZipFile(prev_zip) as z:
        names = {n.split("/")[0] for n in z.namelist()}
        if not all(os.path.exists(os.path.join(CODE_DIR, "data", n)) for n in names):
            z.extractall(os.path.join(CODE_DIR, "data"))
            print(f"[resume] extracted {sorted(names)} from {prev_zip}")

# Per-seed benchmark runs finished by an earlier session (never from the code archive itself).
RUNS_CSV = os.path.join(CODE_DIR, "results", "tables", "benchmark_runs_per_seed.csv")
if os.path.exists(RUNS_CSV):
    os.remove(RUNS_CSV)
prev_runs = [p for p in find("benchmark_runs_per_seed.csv", "previous benchmark runs") if "GAN" in p]
if prev_runs:
    import pandas as pd
    best_runs = max(prev_runs, key=lambda p: len(pd.read_csv(p)))
    os.makedirs(os.path.dirname(RUNS_CSV), exist_ok=True)
    shutil.copy(best_runs, RUNS_CSV)
    print(f"[resume] {len(pd.read_csv(RUNS_CSV))} benchmark runs restored from {best_runs}")

summary = {"stages": STAGES, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
exp = lambda name: os.path.join(CODE_DIR, "experiments", name)  # noqa: E731

# 5. Stages
if "wgan" in STAGES:
    from src.training.train_wgan_gp import train_cwgan_gp
    r = train_cwgan_gp(
        manifest_path=split_path("train"), cache_path=cache_path("train"),
        experiment_id=WGAN_EXPERIMENT, epochs=WGAN_EPOCHS, batch_size=GEN_BATCH_SIZE,
        num_workers=NUM_WORKERS, time_budget_hours=remaining_hours() - 0.25,
    )
    summary["wgan"] = {"completed": r["completed"], "last_epoch": r["last_epoch"], "target": WGAN_EPOCHS}

if "vae" in STAGES:
    from src.training.train_vae import train_vae
    train_vae(manifest_path=split_path("train"), cache_path=cache_path("train"), epochs=VAE_EPOCHS,
              batch_size=GEN_BATCH_SIZE, output_dir=exp("vae_full"), num_workers=NUM_WORKERS,
              time_budget_hours=remaining_hours() - 0.25)

if "cgan" in STAGES:
    from src.training.train_cgan import train_cgan
    train_cgan(manifest_path=split_path("train"), cache_path=cache_path("train"), epochs=CGAN_EPOCHS,
               batch_size=GEN_BATCH_SIZE, output_dir=exp("cgan_full"), num_workers=NUM_WORKERS,
               time_budget_hours=remaining_hours() - 0.25)

if "synth" in STAGES:
    from src.filtering.adaptive_filter import run_adaptive_filtering_pipeline
    from src.evaluation import generate_comparative_data as gcd
    wgan_ckpt = os.path.join(exp(WGAN_EXPERIMENT), "checkpoints", "latest.pt")
    data = lambda name: os.path.join(CODE_DIR, "data", name)  # noqa: E731
    have = lambda name: os.path.isfile(os.path.join(data(name), "synthetic_manifest.csv"))  # noqa: E731
    if have("synthetic") and have(os.path.join("synthetic_ablation", "stage123")):
        print("[synth] filtered + ablation sets already present; skipping filtering")
    else:
        run_adaptive_filtering_pipeline(checkpoint_path=wgan_ckpt, val_cache=cache_path("valid"),
                                        train_cache=cache_path("train"), output_dir=data("synthetic"))
    if not have("synthetic_cwgan_unfiltered"):
        gcd.generate_cwgan_unfiltered_data(checkpoint_path=wgan_ckpt, output_dir=data("synthetic_cwgan_unfiltered"))
    if not have("synthetic_vae"):
        gcd.generate_vae_synthetic_data(checkpoint_path=os.path.join(exp("vae_full"), "checkpoints", "latest.pt"),
                                        output_dir=data("synthetic_vae"))
    if not have("synthetic_cgan"):
        gcd.generate_cgan_synthetic_data(checkpoint_path=os.path.join(exp("cgan_full"), "checkpoints", "latest.pt"),
                                         output_dir=data("synthetic_cgan"))
    print(f"[timing] synthetic data ready after {(time.time() - T0) / 3600:.2f}h")

if "bench" in STAGES:
    from src.evaluation.run_three_model_benchmark import run_full_comparative_suite
    df = run_full_comparative_suite(train_cache=cache_path("train"), val_cache=cache_path("valid"),
                                    test_cache=cache_path("test"), num_workers=NUM_WORKERS,
                                    regimes_to_run=BENCH_REGIMES, time_budget_hours=remaining_hours() - 0.25,
                                    include_ablation=True, resume=True)
    summary["bench"] = df.to_dict(orient="records")
    from src.evaluation.ablation import generate_ablation_summary
    try:
        summary["ablation"] = generate_ablation_summary().to_dict(orient="records")
    except (FileNotFoundError, ValueError) as e:  # e.g. time budget cut the ablation runs
        print(f"[ablation] not generated: {e}")

# Bundle synthetic images into one archive (keeps the kernel output to a few files) and drop
# the folders from the output; the next run extracts the archive (see step 4).
syn_dirs = sorted(d for d in glob.glob(os.path.join(CODE_DIR, "data", "synthetic*")) if os.path.isdir(d))
if syn_dirs:
    with zipfile.ZipFile(os.path.join(WORK, "synthetic_data.zip"), "w", zipfile.ZIP_STORED) as z:
        for d in syn_dirs:
            for root, _, files in os.walk(d):
                for fn in files:
                    full = os.path.join(root, fn)
                    z.write(full, os.path.relpath(full, os.path.join(CODE_DIR, "data")))
    for d in syn_dirs:
        for fn in glob.glob(os.path.join(d, "**", "*.csv"), recursive=True):  # keep manifests readable
            keep = os.path.join(WORK, "synthetic_manifests", os.path.relpath(fn, os.path.join(CODE_DIR, "data")))
            os.makedirs(os.path.dirname(keep), exist_ok=True)
            shutil.copy(fn, keep)
        shutil.rmtree(d)
    print(f"[output] synthetic data archived: {[os.path.basename(d) for d in syn_dirs]}")

summary["wall_clock_hours"] = round((time.time() - T0) / 3600, 3)
with open(os.path.join(WORK, "run_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
