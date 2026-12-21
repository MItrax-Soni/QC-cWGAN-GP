### Benchmark (mean ± std over seeds)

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

### Filtering statistics

| Class | Class_ID | Candidates | Critic_Accepted | Similarity_Accepted | Unique_Samples | Final_Accepted |
|---|---|---|---|---|---|---|
| contempt | 1 | 6000 | 2970 | 2311 | 2208 | 2000 |
| sleepy | 7 | 6000 | 2852 | 1648 | 1560 | 1560 |

### Classifier-based ablation

| Setting | Stage survivors | Survival (%) | Synthetic imgs | Seeds | Accuracy (%) | Macro F1 (%) | Minority Recall (%) |
|---|---|---|---|---|---|---|---|
| No Filtering (Raw Generated) | 12000 | 100.0 | 4000 | 3 | 76.69 ± 0.66 | 72.57 ± 0.29 | 68.05 ± 1.96 |
| Stage 1 (Critic Filter Only) | 5822 | 48.5 | 3560 | 3 | 77.24 ± 1.07 | 73.60 ± 1.31 | 69.15 ± 3.45 |
| Stages 1+2 (+ Similarity) | 3959 | 33.0 | 3560 | 3 | 76.94 ± 0.36 | 73.25 ± 0.16 | 71.32 ± 3.40 |
| Stages 1+2+3 (+ pHash Unique) | 3768 | 31.4 | 3560 | 3 | 77.82 ± 0.62 | 73.92 ± 0.42 | 71.16 ± 2.96 |
| All 4 Stages (Proposed) | 3560 | 29.7 | 3560 | 3 | 77.49 ± 0.99 | 74.07 ± 1.62 | 72.57 ± 0.38 |
