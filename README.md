# Adaptive Quality-Controlled cWGAN-GP for Long-Tailed Facial Expression Recognition

**Project Title:** GAN-Based Synthetic Data Augmentation for Improving Model Generalization  
**Domain:** Deep Learning, Generative Adversarial Networks (GANs), Computer Vision, Class Imbalance  
**Framework:** PyTorch  
**Status:** Complete (December 2026). Final results are in Section 5; no further training is planned.  

---

## 1. Project Overview

Facial Expression Recognition (FER) models trained on real-world datasets suffer severe performance degradation on minority emotional expressions due to extreme class imbalance (long-tailed distribution). Standard data augmentation methods (e.g., random flips, rotations, jitter) only provide superficial geometric variations and do not expand semantic diversity. Conversely, unconstrained synthetic data generation introduces noisy, low-fidelity, or mode-collapsed artifacts that corrupt downstream classifiers.

This repository provides an end-to-end, reproducible research implementation of **Adaptive Quality-Controlled Conditional Wasserstein GAN with Gradient Penalty (cWGAN-GP)**. The framework:
1. Generates class-conditioned $64 \times 64$ facial expression samples for underrepresented emotions.
2. Applies a rigorous **4-Stage Adaptive Quality Filter**:
   - **Stage 1: Critic-Score Filtering** (Wasserstein distribution quantile cutoff).
   - **Stage 2: Feature-Space Similarity Filtering** (Cosine similarity bounds using ResNet-18 embeddings).
   - **Stage 3: Perceptual Hash Duplicate Detection** (pHash + Hamming distance to eliminate identical or near-identical images).
   - **Stage 4: Diversity Maximization** (Greedy max-min dispersion in feature space to ensure broad latent coverage).
3. Augments downstream **ResNet-18** classifiers to evaluate empirical generalization gains on held-out test data.

---

## 2. Repository Structure

```
QC-cWGAN-GP/
├── .agents/
│   └── rules/gan-rule.md              # Research and engineering constraints
├── 9 Facial Expressions you need/     # Reference dataset annotations & configuration
├── configs/
│   └── config.yaml                    # Master project hyperparameters and paths
├── data/
│   ├── splits/                        # Leakage-free train, valid, test, pilot manifests
│   ├── synthetic/                     # Filtered, accepted class-conditional synthetic faces
│   └── augmented/                     # Combined dataset manifests
├── notebooks/
│   └── cWGAN_GP_1000_Epochs.ipynb     # Self-contained 1,000-epoch GPU training notebook
├── results/
│   ├── figures/                       # Publication figures (loss curves, confusion matrices, ablation charts)
│   ├── reports/                       # Environment & dataset audit JSON reports
│   └── tables/                        # Empirical evaluation, ablation, and filtering metrics
├── src/
│   ├── data/                          # YOLO parsing, face cropping, dataset loaders
│   ├── evaluation/                    # Metrics (Accuracy, Macro F1, Minority Recall), comparison, ablation
│   ├── filtering/                     # 4-stage adaptive quality control filter implementations
│   ├── generation/                    # Fixed-noise tracking and sample generators
│   ├── models/                        # Conditional Generator, Critic, CVAE, cGAN, ResNet-18
│   ├── training/                      # cWGAN-GP, CVAE, cGAN, and ResNet-18 training engines
│   ├── utils/                         # Device detection, system monitors, atomic checkpointing
│   └── visualization/                 # Loss curves, grids, confusion matrices, bar plots
├── tests/                             # Full unit test suite (18 unit tests, 100% pass)
├── main.py                            # Master unified CLI entrypoint
├── IMPLEMENTATION_STATUS.md           # Persistent phase-by-phase implementation log
├── requirements.txt                   # Dependency specifications
└── README.md                          # Comprehensive documentation
```

---

## 3. Dataset Pipeline & Class Distribution

The dataset ("9 Facial Expressions for YOLO", ~4 GB) contains 9 emotion categories:
- `angry`, `contempt`, `disgust`, `fear`, `happy`, `natural`, `sad`, `sleepy`, `surprised`

The empirical audit discovered an **imbalance ratio of 13.16:1**, where `happy`, `sad` and `angry` dominate (13,831 / 11,969 / 11,193 training images), while `contempt` (2,543) and `sleepy` (1,051) form the minority tail:
- `yolo_parser.py`: Parses normalized YOLO bounding boxes `[class_id, x_center, y_center, width, height]` and converts them into pixel coordinates with boundary clamping.
- `preprocessing.py`: Crops facial regions, resizes via bilinear interpolation to $64 \times 64$, and normalizes pixel values to $[-1, 1]$.
- `split_data.py`: Creates train, validation, and test splits with zero test data leakage.

---

## 4. Proposed Architecture & Methodology

### 4.1 Conditional WGAN-GP
- **Generator**: Combines 100-dimensional Gaussian noise $z \sim \mathcal{N}(0, I)$ and class embeddings through transposed convolutions, batch normalization, ReLU, and Tanh output activations to synthesize $(B, 3, 64, 64)$ faces.
- **Critic**: 4 strided convolutional layers with Instance Normalization (no Batch Normalization to preserve 1-Lipschitz continuity) and LeakyReLU (0.2). Outputs unconstrained scalar Wasserstein scores.
- **Gradient Penalty**: $\lambda_{GP} = 10.0$ computed on random linear interpolates $\hat{x} = \epsilon x_{real} + (1-\epsilon) x_{fake}$:
  $$\mathcal{L}_D = \mathbb{E}[D(G(z, y), y)] - \mathbb{E}[D(x, y)] + \lambda_{GP} \mathbb{E}\left[\left(\|\nabla_{\hat{x}} D(\hat{x}, y)\|_2 - 1\right)^2\right]$$

### 4.2 4-Stage Adaptive Quality Filtering
1. **Critic-Score Filter** (`src/filtering/critic_filter.py`): Rejects samples falling below class-specific validation score quantiles.
2. **Feature Similarity Filter** (`src/filtering/similarity_filter.py`): Computes 512-dim normalized feature representations using a pretrained ResNet-18 backbone; keeps a candidate only if its nearest-neighbour cosine similarity to real training faces lies within per-class bounds calibrated on the validation split (low quantile 0.05, high quantile 0.99), rejecting both outliers and near-copies of training images.
3. **Perceptual Duplicate Filter** (`src/filtering/duplicate_filter.py`): Computes perceptual hashes (pHash) and discards near-duplicates within Hamming distance $\le 6$, both among candidates and against real minority-class training faces.
4. **Diversity Maximization** (`src/filtering/diversity_filter.py`): Executes greedy facility dispersion in feature space to retain candidates that maximize pairwise Euclidean distance, spreading the kept samples across the minority-class feature space.

---

## 5. Experimental Results

All numbers below come from full-dataset runs on a Kaggle Tesla T4 (2026-12-21/22) and are
generated from the CSVs in `results/tables/` by `python -m src.evaluation.report_tables`.
Earlier numbers in this repository came from a 450-image pilot split with preprocessing bugs and
are withdrawn (see `IMPLEMENTATION_STATUS.md`, Section 0).

**Setup.**
- Data: train 64,864 / validation 1,720 / test 1,700 face crops (64×64), 9 classes; minority
  classes for augmentation: `contempt` (2,543 train) and `sleepy` (1,051 train).
- Generative models: cWGAN-GP 250 epochs (10.2 GPU-hours); conditional VAE and vanilla cGAN
  50 epochs each. Training curves: `results/figures/generative_training_curves.png`.
- Classifier: ImageNet-pretrained ResNet-18, up to 50 epochs with early stopping on validation
  macro F1 (patience 10), seeds 42/43/44. Every regime except the baseline uses the same
  traditional augmentation (flip + colour jitter); synthetic regimes only add images to
  `contempt` and `sleepy`. Test metrics are reported as mean ± std over the 3 seeds.

### 5.1 Benchmark (test set, mean ± std over 3 seeds)

| Regime | Seeds | Synthetic imgs | Accuracy (%) | Macro F1 (%) | Minority Recall (%) | Contempt Recall (%) | Sleepy Recall (%) |
|---|---|---|---|---|---|---|---|
| No Augmentation (Baseline) | 3 | 0 | 75.79 ± 0.94 | 71.87 ± 1.25 | 66.43 ± 5.10 | 54.90 ± 7.26 | 82.83 ± 6.31 |
| Traditional Augmentation | 3 | 0 | 77.33 ± 0.12 | 73.50 ± 0.73 | 69.83 ± 3.26 | 58.33 ± 6.63 | 85.86 ± 4.63 |
| VAE-based Augmentation | 3 | 4000 | 77.10 ± 0.42 | 73.48 ± 0.48 | 70.50 ± 0.57 | 59.31 ± 5.57 | 86.87 ± 4.63 |
| Vanilla cGAN Augmentation | 3 | 4000 | 76.51 ± 0.50 | 72.57 ± 1.04 | 68.17 ± 5.74 | 59.80 ± 5.95 | 84.85 ± 8.02 |
| cWGAN-GP (No Filtering) | 3 | 4000 | 76.69 ± 0.66 | 72.57 ± 0.29 | 68.05 ± 1.96 | 57.35 ± 10.60 | 81.82 ± 3.03 |
| cWGAN-GP + Quality Filter (Proposed) | 3 | 3560 | 77.49 ± 0.99 | 74.07 ± 1.62 | 72.57 ± 0.38 | 65.20 ± 3.39 | 85.86 ± 1.75 |
| Ablation: Stage 1 only | 3 | 3560 | 77.24 ± 1.07 | 73.60 ± 1.31 | 69.15 ± 3.45 | 53.92 ± 2.25 | 87.88 ± 5.25 |
| Ablation: Stages 1+2 | 3 | 3560 | 76.94 ± 0.36 | 73.25 ± 0.16 | 71.32 ± 3.40 | 60.78 ± 7.55 | 89.90 ± 7.63 |
| Ablation: Stages 1+2+3 | 3 | 3560 | 77.82 ± 0.62 | 73.92 ± 0.42 | 71.16 ± 2.96 | 61.27 ± 1.70 | 83.84 ± 6.31 |

Minority recall is the mean recall of `contempt`, `disgust` and `sleepy`.

### 5.2 Filtering statistics (6,000 candidates per class, target 2,000)

| Class | Class_ID | Candidates | Critic_Accepted | Similarity_Accepted | Unique_Samples | Final_Accepted |
|---|---|---|---|---|---|---|
| contempt | 1 | 6000 | 2970 | 2311 | 2208 | 2000 |
| sleepy | 7 | 6000 | 2852 | 1648 | 1560 | 1560 |

Thresholds were calibrated on the validation split: stage 1 keeps scores above the 35th percentile
of real validation critic scores; stage 2 uses per-class nearest-neighbour cosine bounds from real
validation faces (contempt [0.880, 0.992], sleepy [0.769, 0.993]); stage 3 rejects images within
Hamming distance 6 of each other or of a real minority training face.

### 5.3 Classifier-based ablation (equal-size synthetic sets, 3 seeds)

| Setting | Stage survivors | Survival (%) | Synthetic imgs | Seeds | Accuracy (%) | Macro F1 (%) | Minority Recall (%) |
|---|---|---|---|---|---|---|---|
| No Filtering (Raw Generated) | 12000 | 100.0 | 4000 | 3 | 76.69 ± 0.66 | 72.57 ± 0.29 | 68.05 ± 1.96 |
| Stage 1 (Critic Filter Only) | 5822 | 48.5 | 3560 | 3 | 77.24 ± 1.07 | 73.60 ± 1.31 | 69.15 ± 3.45 |
| Stages 1+2 (+ Similarity) | 3959 | 33.0 | 3560 | 3 | 76.94 ± 0.36 | 73.25 ± 0.16 | 71.32 ± 3.40 |
| Stages 1+2+3 (+ pHash Unique) | 3768 | 31.4 | 3560 | 3 | 77.82 ± 0.62 | 73.92 ± 0.42 | 71.16 ± 2.96 |
| All 4 Stages (Proposed) | 3560 | 29.7 | 3560 | 3 | 77.49 ± 0.99 | 74.07 ± 1.62 | 72.57 ± 0.38 |

Each ablation row adds the same number of images (a random subset of that stage's survivors), so
the rows differ only in which filter stages were applied. The raw row uses 4,000 images.

### 5.4 Findings

1. **Filtering helps relative to unfiltered cWGAN-GP samples.** With fewer images (3,560 vs
   4,000), the filtered set improves macro F1 by +1.5 points (74.07 vs 72.57), minority recall by
   +4.5 points (72.57 vs 68.05) and contempt recall by +7.9 points (65.2 vs 57.4).
2. **Against traditional augmentation alone the gains are small.** Accuracy +0.16 and macro F1
   +0.57 points are within one seed standard deviation. Minority recall +2.7 points and contempt
   recall +6.9 points are larger, with lower variance across seeds, but 3 seeds are not enough
   for a significance claim.
3. **Unfiltered generative augmentation does not beat traditional augmentation.** VAE, cGAN and
   raw cWGAN-GP samples are all at or below the traditional-augmentation regime on accuracy and
   macro F1.
4. **The ablation shows no clean monotonic trend.** Accuracy and macro F1 stay within about one
   point across stages. Minority recall rises from 69.2 (stage 1) to 71.3 (stages 1+2) and 72.6
   (all 4 stages), and the full pipeline has the lowest variance. For `sleepy`, stages 1–3 left
   only 1,560 images, so stage 4 had nothing to remove; the "Stages 1+2+3" and "All 4 stages" sets
   differ only in their `contempt` images.

5. **The vanilla cGAN mode-collapsed on the minority classes.** For a fixed class label it
   ignores most of the noise input: `contempt` samples are nearly one face and `sleepy` has a
   handful of variants (`results/figures/synthetic_samples_comparison.png`). This was checked
   with both eval-mode and training-mode (mixed-class batch) sampling, so it is a property of the
   trained model, not of the generation code. The VAE samples are diverse but blurry; the
   cWGAN-GP samples are diverse with visible artifacts.

### 5.5 Deviations from the plan

- cWGAN-GP was trained for 250 epochs, not 1,000 (compute budget); the Wasserstein estimate had
  levelled off at about 14–15 by epoch 50. The VAE and cGAN were trained for 50 epochs.
- `sleepy` reached only 1,560 filtered images (target 2,000), so the proposed and ablation regimes
  add 3,560 images instead of 4,000.
- Stage 2 uses validation-calibrated bounds instead of the fixed [0.30, 0.85] range
  (`filtering.stage2.method: validation_quantile` in `configs/config.yaml`); the fixed range
  accepted almost every candidate.

### Figures (`results/figures/`)
- `architecture_accuracy_comparison.png`: all regimes, with seed standard deviation as error bars.
- `ablation_study_chart.png`: ablation metrics with error bars.
- `generative_training_curves.png`: cWGAN-GP, VAE and cGAN training curves.
- `synthetic_samples_comparison.png`: random synthetic `contempt`/`sleepy` samples from each generator.
- `confusion_matrix_<regime>_seed42.png`: test confusion matrices (seed 42).
- `class_distribution.png`, `sample_face_crops_grid.png`: dataset overview.
- Generator samples: `experiments/{cwgan_gp_full,vae_full,cgan_full}/samples/`.

---

## 6. Installation & Quickstart

### Prerequisites
- Python 3.10+
- PyTorch 2.1+
- A CUDA GPU supported by your PyTorch build for training (the code falls back to CPU
  otherwise). Full-scale training was run on Kaggle T4 GPUs; see `kaggle/README.md`.

```bash
git clone https://github.com/MItrax-Soni/QC-cWGAN-GP.git
cd QC-cWGAN-GP
pip install -r requirements.txt

# Dataset: "9 Facial Expressions for YOLO" (Kaggle: aklimarimi/8-facial-expressions-for-yolo).
# Put archive.zip in data/raw/, or point GAN_DATASET_ZIP at the zip or at the extracted folder
# that contains "9 Facial Expressions you need/".
export GAN_DATASET_ZIP=/path/to/archive.zip
```

### Running the pipeline via CLI (`main.py`)

```bash
# Unit tests (dataset-dependent tests are skipped when the dataset is absent)
python main.py --mode test

# Optional: pre-crop all faces once (much faster training; identical tensors)
python -m src.data.face_cache --manifest data/splits/train_manifest.csv --output data/processed/train_64.npz

# Train cWGAN-GP on the full training split (resumes automatically; stops cleanly at the time budget)
python main.py --mode train_wgan --experiment_id cwgan_gp_full --epochs 250 --batch_size 64 \
    --cache data/processed/train_64.npz --num_workers 4 --time_budget_hours 11

# Train the baselines
python main.py --mode train_vae --epochs 50 --batch_size 64
python main.py --mode train_cgan --epochs 50 --batch_size 64

# 4-stage quality filtering (default checkpoint: experiments/cwgan_gp_full/checkpoints/latest.pt)
python main.py --mode filter

# Inspect samples from a checkpoint
python main.py --mode generate

# Benchmarks and ablation (see src/evaluation/run_three_model_benchmark.py and ablation.py)
python main.py --mode evaluate
python main.py --mode ablation
```

Missing checkpoints, synthetic data or statistics stop the run with an error; nothing falls
back to untrained models or placeholder numbers.

---

## 7. Running on Kaggle GPUs (how the reported results were produced)

`kaggle/kaggle_runner.py` runs the pipeline as Kaggle script kernels within Kaggle's 12-hour
session limit; `kaggle/README.md` has the commands. The reported results used three sessions
on a Tesla T4:

| Session | Stages | Wall clock |
|---|---|---|
| run1 | cWGAN-GP, 250 epochs (≈148 s/epoch) | 10.2 h |
| run2 | conditional VAE + vanilla cGAN, 50 epochs each | 2.1 h |
| run3 | filtering, synthetic sets, 9 regimes × 3 seeds benchmark, ablation | 6.8 h |

Training and the benchmark resume from the previous session's output if a session hits its time
budget. `notebooks/cWGAN_GP_1000_Epochs.ipynb` is the older Colab notebook for longer runs; it was
not used for the reported results.

---

## 8. Research Integrity & Verification Guarantees

1. **No Test Leakage:** The test split was never used for GAN training, filter calibration or model selection. The validation split is used only to calibrate the filter thresholds and for classifier early stopping.
2. **Empirical Ground Truth:** All numbers in `results/tables/` are generated directly from execution, never hardcoded or fabricated.
3. **Fault Tolerance:** Atomic checkpointing (`latest.pt` with temporary atomic replacement) guarantees zero corrupted checkpoints on abrupt system termination or power loss.
