# Screening Funnel

## Overview

Each binding site is screened through a two-stage active learning funnel: a fast tabular surrogate (LightGBM) followed by a high-fidelity 3D equivariant surrogate (PaiNN). Both stages reuse the same active learning loop and share a locked per-site validation set.

Descriptors and 3D structures are produced during [candidate preprocessing](candidates.md). Because preprocessing is independent of the binding site, its computational cost is amortized across every site's funnel.

```mermaid
flowchart TD
    FullPool[("Preprocessed Candidates<br>(3D data + tabular features)")]:::pool
    Stage1("Stage 1: LightGBM<br>Tabular descriptors, N rounds"):::stage1
    Stage2("Stage 2: PaiNN<br>3D data, M rounds"):::stage2
    Final(["Final Selection"]):::out

    FullPool --> Stage1
    Stage1 -->|"top survivor_fraction"| Stage2
    Stage2 --> Final

    classDef pool fill:#38bdf824,stroke:#0284c7,stroke-width:1.5px
    classDef stage1 fill:#3b82f624,stroke:#3b82ce,stroke-width:1.5px
    classDef stage2 fill:#3b82f636,stroke:#2563eb,stroke-width:2px
    classDef out fill:#10b98124,stroke:#059669,stroke-width:1.5px
```

## Shared Active Learning Loop

Both stages run the same cycle against the locked per-site validation set:

```mermaid
flowchart TD
    Pool[("Candidate Pool<br>(Full Pool or Survivors)")]:::data

    subgraph ValSetup ["Validation Setup (per site)"]
        direction TB
        ValSample["Random Slice"]:::step
        ValDock{"Dock<br>Validation Set"}:::step
        ValSet[("Locked Validation Set<br>(manifest)")]:::data

        ValSample --> ValDock
        ValDock --> ValSet
    end

    subgraph ALLoop ["Active Learning Loop (per stage)"]
        direction TB
        Sample["Sample<br>(R0: random;<br>R1+: top + uncertain + random)"]:::step
        Dock{"Run Docking"}:::step
        Labels[("Docked Labels")]:::data
        Train{"Train Surrogate"}:::stage
        Model[("Surrogate Model")]:::data
        Predict{"Score Remaining<br>Undocked Pool"}:::step

        Sample --> Dock
        Dock --> Labels
        Labels --> Train
        Train --> Model
        Model --> Predict
        Predict -->|"next round<br>(excl. val & prior)"| Sample
    end

    Pool --> ValSample
    Pool --> Sample
    ValSet -. "eval" .-> Train
    Predict -->|"final scores"| Out[("Stage Output")]:::data

    classDef data fill:#38bdf824,stroke:#0284c7,stroke-width:1.5px
    classDef step fill:#94a3b810,stroke:#94a3b8,stroke-width:1px
    classDef stage fill:#3b82f62e,stroke:#3b82ce,stroke-width:2px

    style ValSetup fill:#94a3b80d,stroke:#64748b,stroke-width:1.5px
    style ALLoop fill:#3b82f610,stroke:#3b82ce,stroke-width:1.5px
```

### Loop Steps

1. **Sample:** Round 0 draws randomly; subsequent rounds select a mix of top-predicted, most-uncertain, and random candidates (excluding the validation set and prior rounds).
1. **Dock:** Run physics-based docking on the sampled batch to generate ground-truth labels.
1. **Train:** Fit the stage's surrogate model on all docked data accumulated in that stage so far, evaluated against the locked validation set.
1. **Score:** Score the remaining undocked pool to drive the next round's sampling, or emit final stage outputs after the last round.

## Stage Comparison

| Stage | Model | Input Pool | Features | Rounds | Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1** | LightGBM | Full preprocessed library | Tabular descriptors | `N` | Top `survivor_fraction` |
| **Stage 2** | PaiNN | Stage 1 survivors | 3D/structural data | `M` | Final refined selection |

- **Decoupled execution:** Stage 1 and Stage 2 are separate workflows, so Stage 2 can be re-run or tuned independently without re-executing Stage 1.

## Reliability & Idempotency

- **Manifest-Based Skipping:** Sampling, validation docking, and model training each record their input/config fingerprints and completion state so retries or re-runs skip already-completed work.
