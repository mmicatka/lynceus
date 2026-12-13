# Per-Site Virtual Screening Funnel & Active Learning Plan

## 1. End-to-End Funnel Architecture

Reduce an $O(10^9)$ candidate library to $O(10\text{k}\text{--}100\text{k})$ compounds per binding site for high-accuracy GPU docking, followed by $O(100)$ selections for wet-lab validation.

- **Infrastructure & Data:** Orchestrated via an **Argo Workflows** DAG operating on pre-partitioned **Parquet** shards. 2D/3D molecular fingerprints and $K$ 3D conformers per molecule are precomputed across the library.
- **Stage 1 — Bulk Filter (CPU Fan-Out):**
  - **Model:** Per-site LightGBM trained on 2D + 3D fingerprints.
  - **Cutoff:** Top **5%–10%** ($50\text{M}\text{--}100\text{M}$ compounds), retaining ~80.3%–93.4% recall of true top-1% hits while cutting Stage 2 volume by $10\times\text{--}20\times$.
- **Stage 2a — Fast 3D Geometric Filter (GPU Fan-Out):**
  - **Model:** 3–5 model ensemble of a per-site 3D equivariant / geometric neural network (e.g., **PaiNN** or fine-tuned **Uni-Mol**).
  - **Execution:** Evaluates only the lowest-energy conformer ($C_1$) across the $50\text{M}\text{--}100\text{M}$ Stage 1 survivors, filtering down to **~2M** candidates via Lower Confidence Bound ($\mu - \beta\sigma$).
- **Stage 2b — Multi-Conformer Ensemble Scoring (GPU Step):**
  - **Execution:** Evaluates all **$K$ precomputed conformers** across the 3–5 model ensemble on the ~2M Stage 2a survivors.
  - **Conformer Aggregation:** Annealed **LogSumExp (soft-min) pooling** over per-conformer predicted energies $\hat{y}_k$ so the most bioactive-compatible conformer drives the molecular score with smooth gradients.
- **Stage 3 — GPU Docking & Wet-Lab Selection:**
  - Dock the $10\text{k}\text{--}100\text{k}$ acquired candidates per site and advance the top $O(100)$ hits to wet-lab testing.

---

## 2. Training Objective & Active Learning Loop

- **Tail-Weighted Ranking Loss:** Combine **Huber loss** (score calibration) with an **in-batch pairwise margin ranking loss** anchored on top-5% binders ($y_i < y_j$) to optimize extreme early enrichment (`BEDROC 160.9`).

- **Diversity-Aware Acquisition:** Rank Stage 2b predictions by $\text{LCB}(x) = \mu(x) - \beta\sigma(x)$ and apply **greedy Murcko scaffold capping** (e.g., max 5–10 molecules per scaffold) to prevent chemical series collapse before GPU docking.
- **Closed-Loop Retraining:**
  - Maintain a **frozen random holdout set** (never augmented with AL selections) for unbiased EF and BEDROC tracking across rounds.
  - Append newly docked AL batches to the training pool and retrain both **Stage 1 LightGBM** and the **Stage 2 3D ensemble** each round.

---

## 3. Remaining Decisions Before Implementation

1. **Stage 2 Backbone:** Lightweight custom **PaiNN** (~15k–30k conformers/sec/GPU) vs. pretrained **Uni-Mol / Uni-Mol2** (stronger 3D priors if Round 0 labels per site are small).
1. **Parquet Schema:** Exact column names, coordinate tensor layout (`(K, N, 3)` vs. flattened), and conformer count $K$.
1. **Round 0 Scale:** Number of initial docked training labels per site to size model capacity, batch size, and ensemble count.
