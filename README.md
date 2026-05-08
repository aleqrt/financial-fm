# Financial Foundation Model for Bankruptcy Prediction

Code repository for the paper:

> **Live Long and Prosper. How Corporate Misconduct Affects the Prediction of Firms’ Crisis Using AI**
> Academy of Management Proceedings, 2025 — [https://doi.org/10.5465/AMPROC.2025.24461abstract](https://doi.org/10.5465/AMPROC.2025.24461abstract)

---

## Overview
#### Predicting Company Failure with Temporal Financial Embeddings and Social-Legal Indicators

This project predicts company bankruptcy by combining **nine-year financial trajectories** with **social and legal risk indicators** from management profiles.

The pipeline has two stages:

1. **Self-supervised pretraining** — A Transformer encoder trained with a masked autoencoder (MAE) objective compresses financial time series (from the Orbis database) into low-dimensional latent vectors.
2. **Supervised classification** — The learned embeddings are combined with LexisNexis management-risk features and fed to Logistic Regression, Random Forest, and MLP classifiers to predict bankruptcy.

Three experimental datasets are evaluated:

| Dataset | Features |
|---------|----------|
| **D1** | Financial embeddings only (Orbis) |
| **D2** | LexisNexis social/legal indicators only |
| **D3** | Financial embeddings + LexisNexis (combined) |

**Best result:** Random Forest on D3 — Accuracy 84.46%, F1 84.36%, ROC AUC 0.930.

Counterfactual explanations via nearest-neighbor search in the embedding space are used to identify the specific financial trajectories that distinguish failed companies from similar non-failed ones.

---

## Architecture

```
Orbis financial data (9 years × 15 features)
        │
        ▼
┌─────────────────────────────┐
│  Transformer MAE Pretraining │  ← train_mae.py
│  (masked autoencoder)        │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Embedding Extraction        │  ← compute_vembs_mae.py
│  (mean pooling, d=128)       │
└─────────────────────────────┘
        │                    LexisNexis features
        │                    (PEP, adverse media,
        │                     legal actions)
        └──────────┬──────────┘
                   ▼
┌─────────────────────────────┐
│  Supervised Classifiers      │  ← train_vembs.py / train_lexis.py
│  LR · Random Forest · MLP   │     train_vembs_lexis.py
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Counterfactual Explanation  │  ← counterfactual.py
│  (KNN in latent space)       │
└─────────────────────────────┘
```

---

## Repository Structure

```
financial-fm/
├── src/
│   ├── config.py               # All hyperparameters and paths
│   ├── models.py               # Transformer MAE + MLP definitions
│   ├── data_utils.py           # Dataset loading and sequence creation
│   ├── masking_utils.py        # Progressive masking schedule
│   ├── imputation.py           # Missing value imputation
│   ├── train_mae.py            # Stage 1: MAE pretraining
│   ├── compute_vembs_mae.py    # Stage 2: Embedding extraction
│   ├── train_vembs.py          # Stage 3a: Train on D1 (embeddings only)
│   ├── train_lexis.py          # Stage 3b: Train on D2 (LexisNexis only)
│   ├── train_vembs_lexis.py    # Stage 3c: Train on D3 (combined)
│   ├── test_vembs.py           # Evaluate D1 models
│   ├── test_lexis.py           # Evaluate D2 models
│   ├── test_vembs_lexis.py     # Evaluate D3 models
│   ├── counterfactual.py       # Counterfactual explanation analysis
│   ├── process_data_france.py  # Raw data preprocessing
│   └── utils.py                # Shared utilities (training loop, metrics)
├── datasets/
│   └── financial-fm/
│       ├── self_supervised_data.csv        # Pretraining data (Orbis, all companies)
│       ├── train_data_v1.csv               # Labels for downstream task
│       ├── LexisNexis_train_unique_v3.csv  # LexisNexis features (matched cohort)
│       └── vembs/                          # Extracted embeddings (generated)
├── models/                                 # Saved model checkpoints (generated)
└── results/                                # JSON result files (generated)
```

---

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.9+ is recommended. GPU training is supported automatically when CUDA is available (`config.DEVICE` is set to `"cuda"` if detected).

---

## Data

The datasets used in this study are private and cannot be redistributed:

- **Orbis** — Nine years of annual financial statements (~360,000 companies).
- **LexisNexis** — Social and legal risk indicators for company managers (PEP status, adverse media, legal actions).

The final classification cohort consists of **428 companies** present in both databases.

---

## Running Experiments

All scripts must be run from the `src/` directory:

```bash
cd src
```

### Stage 1 — Pretrain the Transformer MAE

Trains the masked autoencoder on the full Orbis dataset to learn financial embeddings.

```bash
python train_mae.py
```

- Input: `../datasets/financial-fm/self_supervised_data.csv`
- Output: `./models/transformer_pretrain_mae.pth`
- Training curves are saved to `./figures/mae/`
- Hyperparameters (epochs, masking schedule, model size) are in `config.py`

### Stage 2 — Extract Financial Embeddings

Runs the pretrained encoder over all companies and saves mean-pooled sequence embeddings.

```bash
python compute_vembs_mae.py
```

- Input: pretrained model + self-supervised data
- Output: `../datasets/financial-fm/vembs/train_embeddings_mean.pkl`

### Stage 3 — Train Downstream Classifiers

Train on each dataset configuration independently:

```bash
# D1: Financial embeddings only
python train_vembs.py

# D2: LexisNexis social/legal features only
python train_lexis.py

# D3: Combined embeddings + LexisNexis
python train_vembs_lexis.py
```

Each script runs 5-fold cross-validation and saves:
- Per-fold model checkpoints in `./models/`
- Aggregated results (mean ± std) in `./results/`

### Stage 4 — Evaluate on Test Set

```bash
python test_vembs.py        # Evaluate D1
python test_lexis.py        # Evaluate D2
python test_vembs_lexis.py  # Evaluate D3
```

### Stage 5 — Counterfactual Explanation Analysis

Generates counterfactual explanations by finding nearest non-failed neighbors for each failed company in the embedding space and comparing their financial trajectories.

```bash
python counterfactual.py
```

- Output figures are saved to `./figures/counterfactual/`

---

## Key Hyperparameters

All hyperparameters are centralized in `src/config.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `MAX_SEQ_LENGTH` | 9 | Years of financial history per company |
| `D_MODEL` | 128 | Transformer embedding dimension |
| `N_HEADS` | 2 | Number of attention heads |
| `NUM_ENCODER_LAYERS` | 1 | Transformer encoder depth |
| `DIM_FEEDFORWARD` | 512 | Feedforward network size |
| `BATCH_SIZE` | 64 | Pretraining batch size |
| `NUM_EPOCHS` | 30 | Pretraining epochs |
| `PHASE1_MASK_RATIO` | 0.60 | Masking ratio epochs 1–10 |
| `PHASE2_MASK_RATIO` | 0.50 | Masking ratio epochs 11–20 |

---

## Results Summary

| Input | Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **D1 (OB_mean)** | LR | 75.81% ± 1.14% | 71.91% ± 0.33% | 82.25% ± 0.32% | 72.04% ± 0.85% | 0.886 ± 0.009 |
| | RF | 87.67% ± 0.93% | 81.45% ± 1.64% | 81.58% ± 0.81% | 81.47% ± 1.01% | 0.926 ± 0.015 |
| | MLP | 79.07% ± 0.00% | 39.53% ± 0.00% | 50.00% ± 0.00% | 44.16% ± 0.00% | 0.821 ± 0.017 |
| **D2 (LN)** | LR | 67.73% ± 0.06% | 69.55% ± 0.05% | 67.96% ± 0.06% | 67.13% ± 0.06% | 0.817 ± 0.001 |
| | RF | 79.94% ± 0.16% | 82.28% ± 0.20% | 79.73% ± 0.16% | 79.49% ± 0.17% | 0.825 ± 0.011 |
| | MLP | 79.80% ± 0.14% | 82.73% ± 0.12% | 79.57% ± 0.14% | 79.25% ± 0.17% | 0.822 ± 0.002 |
| **D3 (OB_mean + LN)** | LR | 80.54% ± 0.20% | 80.89% ± 0.20% | 80.45% ± 0.20% | 80.45% ± 0.20% | 0.895 ± 0.001 |
| | RF | 84.46% ± 0.34% | 85.08% ± 0.40% | 84.35% ± 0.34% | 84.36% ± 0.34% | 0.930 ± 0.002 |
| | MLP | 79.46% ± 2.28% | 81.77% ± 0.42% | 79.32% ± 2.42% | 78.96% ± 2.83% | 0.889 ± 0.012 |

Full per-fold results are saved to `results/` after running the training scripts.

---

## Citation

```bibtex
@inproceedings{amproc2025bankruptcy,
  title     = {Live Long and Prosper. How Corporate Misconduct Affects the Prediction of Firms’ Crisis Using AI},
  booktitle = {Academy of Management Proceedings},
  year      = {2025},
  doi       = {10.5465/AMPROC.2025.24461abstract}
}
```
