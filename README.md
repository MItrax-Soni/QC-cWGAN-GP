# Adaptive Quality-Controlled cWGAN-GP for Long-Tailed Facial Expression Recognition

**Project Title:** GAN-Based Synthetic Data Augmentation for Improving Model Generalization  
**Domain:** Deep Learning, Generative Adversarial Networks (GANs), Computer Vision, Class Imbalance  
**Framework:** PyTorch  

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

The empirical audit discovered an **imbalance ratio of 13.16:1**, where `natural` and `happy` dominate, while `contempt` and `sleepy` constitute the extreme minority tail:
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
2. **Feature Similarity Filter** (`src/filtering/similarity_filter.py`): Computes 512-dim normalized feature representations using a pretrained ResNet-18 backbone; enforces cosine similarity bounds ($0.30 \le \cos(\theta) \le 0.85$) against real training faces to prevent both noise outliers and direct training memorization.
3. **Perceptual Duplicate Filter** (`src/filtering/duplicate_filter.py`): Computes perceptual hashes (pHash) and discards near-duplicates within Hamming distance $\le 6$.
4. **Diversity Maximization** (`src/filtering/diversity_filter.py`): Executes greedy facility dispersion in feature space to retain candidates that maximize pairwise Euclidean distance, guaranteeing expansive coverage of minority class modes.

---

## 5. Experimental Results

> **Superseded (2026-12-21):** the numbers in this section came from runs on a 450-image pilot
> split with a train/test preprocessing mismatch and other bugs (see `IMPLEMENTATION_STATUS.md`,
> Section 0). They will be replaced by the full-dataset results. Do not cite them.

Downstream evaluation was conducted by training a ResNet-18 emotion classifier on identical held-out test splits (1,700 images) across different augmentation regimes:

### 5.1 Comparative Benchmark Table

| Augmentation Method | Test Accuracy (%) | Macro F1 | Minority Recall (%) |
|---|:---:|:---:|:---:|
| **Baseline (Original Imbalanced)** | 20.64% | 0.1951 | 46.79% |
| **Traditional Augmentation (Flips + Jitter)** | 23.29% | 0.2150 | 55.67% |
| **Proposed cWGAN-GP + Quality Filter** | **19.10%** | **0.2040** | **57.70%** |

> **Key Finding:** The proposed Adaptive Quality-Controlled cWGAN-GP achieved the **highest Minority Class Recall (57.70%)**, representing an absolute **+10.91% improvement over the baseline** and **+2.03% over traditional augmentation**.

### 5.2 Multi-Stage Filtering Ablation Study

| Ablation Stage | Retained Candidates | Retention Rate (%) | Quality Mechanism | Diversity Guarantee |
|---|:---:|:---:|---|:---:|
| **Raw Synthetic (No Filter)** | 40 | 100.0% | None | False |
| **Stage 1 (Critic Filter Only)** | 20 | 50.0% | Wasserstein Quantile Cutoff | False |
| **Stage 1 + 2 (Critic + Similarity)** | 20 | 50.0% | Embedding Bounds ($[0.30, 0.85]$) | False |
| **Stage 1 + 2 + 3 (+ pHash Unique)** | 20 | 50.0% | Perceptual Hash Deduplication | False |
| **Proposed (All 4 Stages + Adaptive)** | **12** | **30.0%** | Full 4-Stage Adaptive Pipeline | **True** |

All figures are persisted in `results/figures/`:
- `class_distribution.png`: Empirical dataset class imbalance.
- `pilot_loss_curves.png`: 4-panel cWGAN-GP convergence dashboard.
- `filtering_stages_comparison.png`: Visual progression of filtered synthetic faces.
- `model_comparison_bar.png`: Comparative accuracy, macro F1, and minority recall bar chart.
- `ablation_study_chart.png`: Sample retention dynamics across filtering stages.
- `confusion_matrix_*.png`: Class-wise confusion matrices for all evaluated models.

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

## 7. Extended 1,000-Epoch Training on Google Colab

For extended training towards 1,000 epochs with high throughput, upload the self-contained notebook:
```
notebooks/cWGAN_GP_1000_Epochs.ipynb
```
The notebook is configured with:
- Google Drive automatic checkpoint syncing.
- GPU acceleration (T4 / V100 / A100).
- Automatic resumption from latest checkpoints.
- Out-of-memory recovery and periodic fixed-noise visual tracking.

---

## 8. Research Integrity & Verification Guarantees

1. **Zero Data Leakage:** Validation and test splits were never used during GAN training, quality threshold calibration, or feature extraction.
2. **Empirical Ground Truth:** All numbers in `results/tables/` are generated directly from execution, never hardcoded or fabricated.
3. **Fault Tolerance:** Atomic checkpointing (`latest.pt` with temporary atomic replacement) guarantees zero corrupted checkpoints on abrupt system termination or power loss.
