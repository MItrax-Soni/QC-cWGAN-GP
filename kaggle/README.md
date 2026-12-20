# Running the pipeline on Kaggle GPUs

The local machine's GPU (GT 710) is not supported by current PyTorch, so training runs on
Kaggle notebooks (Tesla T4) driven by the Kaggle CLI. Everything below is scripted; no
notebook UI is needed.

## Pieces

| Kaggle item | What it holds |
|---|---|
| dataset `aklimarimi/8-facial-expressions-for-yolo` | raw images + YOLO labels (public) |
| dataset `mitraxsoni/qc-cwgan-gp-code` (private) | this repository's code: `src/`, `configs/`, `data/splits/`, `kaggle/`, `main.py` |
| kernel `mitraxsoni/qc-cwgan-gp-runN` (private) | one GPU session running `kaggle/kaggle_runner.py` |

Each run writes to `/kaggle/working`, which becomes the kernel's output. The next run lists
the previous run under `kernel_sources`, and the runner restores from it:
face caches (`cache/*_64.npz`), `GAN/experiments/*` (checkpoints, metrics, samples) and
`GAN/data/synthetic*`.

## Stages (`STAGES` at the top of `kaggle_runner.py`)

| Stage | Does |
|---|---|
| `wgan` | trains cWGAN-GP on the full train split, resuming from the latest checkpoint |
| `vae`, `cgan` | trains the baselines (`experiments/vae_full`, `experiments/cgan_full`) |
| `synth` | 4-stage filtering of cWGAN-GP samples + equal-size VAE / cGAN / raw cWGAN-GP sets (needs internet for ResNet-18 weights) |
| `bench` | 6-regime ResNet-18 benchmark, each regime over the seeds in `config.yaml` |

All stages share `TIME_BUDGET_HOURS` (11 h, under Kaggle's 12 h limit) and stop cleanly with
a checkpoint; the next run continues where it stopped.

## Commands

```bash
# auth: token in ~/.kaggle/access_token
export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"

# 1. upload a new code version (folder containing code.zip + dataset-metadata.json)
kaggle datasets version -p <code_dir> -m "message"

# 2. push a run (folder with run.py = edited kaggle_runner.py, and kernel-metadata.json)
kaggle kernels push -p <run_dir>
kaggle kernels status mitraxsoni/qc-cwgan-gp-runN

# 3. fetch small outputs (log, metrics, samples) without the ~850 MB cache
kaggle kernels output mitraxsoni/qc-cwgan-gp-runN -p out --file-pattern '.*(\.log|\.json|\.csv|\.png)$'
```

Example `kernel-metadata.json`:

```json
{
  "id": "mitraxsoni/qc-cwgan-gp-run2",
  "title": "qc-cwgan-gp-run2",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": false,
  "dataset_sources": ["aklimarimi/8-facial-expressions-for-yolo", "mitraxsoni/qc-cwgan-gp-code"],
  "competition_sources": [],
  "kernel_sources": ["mitraxsoni/qc-cwgan-gp-run1"]
}
```

Set `"enable_internet": true` for runs with the `synth` or `bench` stage (pretrained ResNet-18
weights are downloaded by torchvision).

## Measured cost

- Face cache build (once): ~20 min for 64,864 training faces.
- cWGAN-GP: ~147 s per epoch on one T4 (1,013 batches of 64, 5 critic steps per generator step),
  so ~250 epochs per 11 h session.
