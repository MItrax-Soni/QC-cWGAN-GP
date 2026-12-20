"""
Kaggle GPU runner for cWGAN-GP training on the full training split.

Pushed as a Kaggle script kernel (see kaggle/README.md). Attached inputs:
  - dataset  aklimarimi/8-facial-expressions-for-yolo   (raw images + YOLO labels)
  - dataset  <user>/qc-cwgan-gp-code                     (this repository's code: src/, configs/, data/splits/, main.py)
  - optional kernel output of a previous run             (face caches + checkpoints to resume from)

Everything persistent is written under /kaggle/working (the kernel's output).
"""

import os
import sys
import glob
import json
import shutil
import time
import zipfile

# ---- Run settings (edited per push) -------------------------------------------------
EXPERIMENT_ID = "cwgan_gp_full"
TARGET_EPOCHS = 2
BATCH_SIZE = 64
TIME_BUDGET_HOURS = 11.0
NUM_WORKERS = 4
# -------------------------------------------------------------------------------------

T0 = time.time()
INPUT = "/kaggle/input"
WORK = "/kaggle/working"
CODE_DIR = os.path.join(WORK, "GAN")
CACHE_DIR = os.path.join(WORK, "cache")


def find_one(pattern, what):
    hits = sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))
    print(f"[find] {what}: {hits[:3]}{' ...' if len(hits) > 3 else ''}")
    return hits


# 1. Dataset root: the folder that contains "9 Facial Expressions you need/"
ds_hits = [h for h in find_one("9 Facial Expressions you need", "dataset folder") if os.path.isdir(h)]
if not ds_hits:
    sys.exit("Dataset folder '9 Facial Expressions you need' not found under /kaggle/input")
DATASET_ROOT = os.path.dirname(ds_hits[0])

# 2. Code: a folder containing main.py + src/, or a code.zip
if not os.path.isdir(CODE_DIR):
    mains = [m for m in find_one("main.py", "code main.py") if os.path.isdir(os.path.join(os.path.dirname(m), "src"))]
    if mains:
        shutil.copytree(os.path.dirname(mains[0]), CODE_DIR)
    else:
        zips = find_one("code.zip", "code archive")
        if not zips:
            sys.exit("Project code not found under /kaggle/input")
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(CODE_DIR)
sys.path.insert(0, CODE_DIR)
os.chdir(CODE_DIR)
os.environ["GAN_DATASET_ZIP"] = DATASET_ROOT

import torch  # noqa: E402
from src.data.face_cache import build_face_cache  # noqa: E402
from src.training.train_wgan_gp import train_cwgan_gp  # noqa: E402

print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

# 3. Face caches: reuse from a previous run's output if attached, else build.
os.makedirs(CACHE_DIR, exist_ok=True)
for split in ["train", "valid", "test", "pilot"]:
    out = os.path.join(CACHE_DIR, f"{split}_64.npz")
    if os.path.exists(out):
        continue
    prev = [p for p in find_one(f"{split}_64.npz", f"previous {split} cache") if not p.startswith(WORK)]
    if prev:
        shutil.copy(prev[0], out)
    else:
        build_face_cache(os.path.join(CODE_DIR, "data", "splits", f"{split}_manifest.csv"), out,
                         source=DATASET_ROOT, num_workers=os.cpu_count())
print(f"[timing] caches ready after {time.time() - T0:.0f}s")

# 4. Resume: copy the newest previous checkpoint for this experiment, if attached.
ckpt_dir = os.path.join(CODE_DIR, "experiments", EXPERIMENT_ID, "checkpoints")
if not os.path.exists(os.path.join(ckpt_dir, "latest.pt")):
    prev_exp = [p for p in find_one(os.path.join("experiments", EXPERIMENT_ID), "previous experiment dir")
                if not p.startswith(WORK) and os.path.isfile(os.path.join(p, "checkpoints", "latest.pt"))]
    if prev_exp:
        dst = os.path.join(CODE_DIR, "experiments", EXPERIMENT_ID)
        shutil.copytree(prev_exp[0], dst, dirs_exist_ok=True)
        print(f"[resume] copied previous experiment from {prev_exp[0]}")

# 5. Train (time budget counts from kernel start, leaving margin for output upload).
remaining = TIME_BUDGET_HOURS - (time.time() - T0) / 3600
result = train_cwgan_gp(
    manifest_path=os.path.join(CODE_DIR, "data", "splits", "train_manifest.csv"),
    cache_path=os.path.join(CACHE_DIR, "train_64.npz"),
    experiment_id=EXPERIMENT_ID,
    epochs=TARGET_EPOCHS,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    time_budget_hours=remaining,
)

summary = {
    "experiment_id": EXPERIMENT_ID,
    "target_epochs": TARGET_EPOCHS,
    "batch_size": BATCH_SIZE,
    "completed": result["completed"],
    "last_epoch": result["last_epoch"],
    "wall_clock_hours": round((time.time() - T0) / 3600, 3),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
}
with open(os.path.join(WORK, "run_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
