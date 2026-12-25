# PGK2 Single

## Overview

This run (`pgk2-1m-100k-valid-5-rounds-8k-funnel`) evaluates the two-stage [screening funnel](../../architecture/screening.md) against a single PGK2 structure (`6IIU`) using a 1M uniform subsample of ZINC22.

Each stage runs 5 active learning rounds at 4,096 samples per round against a locked 100,000-compound validation set, with Stage 1 (LightGBM) passing the top 25% (`survivor_fraction: 0.25`) to Stage 2 (PaiNN).

## Configuration

### Run Setup

| Parameter | Value |
| :--- | :--- |
| **Target ensemble** | `PGK2_Single` (PDB `6IIU`, weight `1.0`) |
| **Min pocket score** | `10.0` |
| **Candidates** | ZINC22 uniform subsample (`1,000,000`) |
| **Validation set** | `100,000` |
| **Survivor fraction** | `0.25` (Stage 1 → Stage 2) |

### Screening Funnel Stages

| Setting | Stage 1 (LightGBM) | Stage 2 (PaiNN) |
| :--- | :--- | :--- |
| **Task** | `binary` | `regression` |
| **Active percentile** | `1.0%` | `0.1%` |
| **Rounds × samples** | `5 × 4,096` | `5 × 4,096` |
| **Sampling mix** | 50% top, 45% uncertain, 5% random | 50% top, 45% uncertain, 5% random |

### Model Parameters

**Stage 1 — LightGBM**

- **Features:** `atom_pair`, `autocorr`, `descriptors`, `ecfp`, `functional_groups`, `morse`, `rdf`, `topological_torsion`, `usrcat`, `whim`
- **Hyperparameters:** `num_leaves=200` · `n_estimators=750` · `learning_rate=0.1`

**Stage 2 — PaiNN**

- **Architecture:** `hidden_dim=128` · `num_layers=4` · `num_rbf=20` · `cutoff=5.0`
- **Training:** `lr=0.001` · `max_epochs=40` · `batch_size=128` · `single_conformer=true`

## Results

### BEDROC

| Actives | Stage | α = 8.0 | α = 20.0 | α = 80.5 | α = 160.9 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Top 1%** (996) | Stage 1 (LightGBM) | 0.840 | 0.713 | 0.518 | 0.474 |
| | Stage 2 (PaiNN) | **0.919** | **0.858** | **0.757** | **0.750** |
| **Top 0.1%** (100) | Stage 1 (LightGBM) | 0.920 | 0.835 | 0.629 | 0.514 |
| | Stage 2 (PaiNN) | **0.980** | **0.953** | **0.859** | **0.780** |

![BEDROC Top 1%](./assets/pgk2_single/1m/bedroc_top1.png)

![BEDROC Top 0.1%](./assets/pgk2_single/1m/bedroc_top01.png)

### Recall (Actives Caught)

| Actives | Stage | Top 0.1% | Top 1% | Top 5% | Top 10% | Top 25% |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Top 1%** (996) | Stage 1 (LightGBM) | — | 37.3% (372) | 79.4% (791) | 92.7% (923) | 99.4% (990) |
| | Stage 2 (PaiNN) | — | **60.3%** (601) | **91.1%** (907) | **96.8%** (964) | 98.6% (982) |
| **Top 0.1%** (100) | Stage 1 (LightGBM) | 21.0% (21) | 66.0% (66) | 94.0% (94) | 99.0% (99) | — |
| | Stage 2 (PaiNN) | **39.0%** (39) | **94.0%** (94) | **100%** (100) | **100%** (100) | — |

![Recall Top 1%](./assets/pgk2_single/1m/recall_top1.png)

![Recall Top 0.1%](./assets/pgk2_single/1m/recall_top01.png)
