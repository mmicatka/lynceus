# High-Level Architecture

## Overview

Lynceus is orchestrated with [Argo Workflows](https://argoproj.github.io/workflows/) running on Kubernetes.

A single run carries one target ensemble. Binding sites are detected on every ensemble member in parallel and consolidated into a distinct set of physical binding sites. Meanwhile, raw candidate molecules are preprocessed into 3D structures and tabular features. From that point on, each binding site runs its own independent **two-stage screening funnel** against the shared candidate library:

1. **Stage 1 (LightGBM):** Fast tabular surrogate active learning to screen the full candidate pool and emit filtered survivors.
1. **Stage 2 (PaiNN):** High-fidelity 3D equivariant surrogate active learning to refine the Stage 1 survivors.

This page shows how the stages fit together. Candidate preparation and the screening funnel are covered in detail on their own pages.

## High-Level Workflow

```mermaid
flowchart TD
  subgraph CandidatePrep["Candidate Preparation"]
    direction TB
    RawCandidates[("Raw Candidates")]:::input
    Candidates[("Preprocessed Candidates<br>(3D data + tabular features)")]:::data
    RawCandidates -->|"preprocess"| Candidates
  end

  subgraph Target["Target Ensemble"]
    direction TB
    ProteinEnsemble["Protein Ensemble"]:::input

    subgraph Members["Parallel Site Detection"]
      direction LR
      Member1["Ensemble Member 1"]:::step
      Member2["Ensemble Member 2"]:::step
      MemberN["Ensemble Member N"]:::step
    end

    BindingSites["Consolidated<br>Binding Sites"]:::data

    ProteinEnsemble --> Members
    Members --> BindingSites
  end

  subgraph PerSiteFunnels["Parallel Per-Site Screening Funnels"]
    direction LR
    Funnel1["Site 1"]:::step
    Funnel2["Site 2"]:::step

    subgraph FunnelN["Site N"]
      direction TB
      BindingSiteN["Binding Site N"]:::input
      ValN[("Validation Set N<br>(locked)")]:::data
      S1_N["Stage 1: LightGBM"]:::stage
      S2_N["Stage 2: PaiNN"]:::stage

      BindingSiteN --> ValN
      BindingSiteN --> S1_N
      S1_N -->|"survivors"| S2_N
      ValN -. "eval" .-> S1_N
      ValN -. "eval" .-> S2_N
    end
  end

  BindingSites --> Funnel1
  BindingSites --> Funnel2
  BindingSites --> BindingSiteN
  Candidates --> Funnel1
  Candidates --> Funnel2
  Candidates --> ValN
  Candidates --> S1_N

  classDef data fill:#38bdf824,stroke:#0284c7,stroke-width:1.5px
  classDef input fill:#94a3b824,stroke:#64748b,stroke-width:1.5px
  classDef step fill:#94a3b810,stroke:#94a3b8,stroke-width:1px
  classDef stage fill:#3b82f62e,stroke:#3b82ce,stroke-width:2px

  style CandidatePrep fill:#94a3b80d,stroke:#64748b,stroke-width:1.5px
  style Target fill:#94a3b80d,stroke:#64748b,stroke-width:1.5px
  style Members fill:none,stroke:#94a3b8,stroke-dasharray:4 4
  style PerSiteFunnels fill:none,stroke:#94a3b8,stroke-dasharray:4 4
  style FunnelN fill:#3b82f610,stroke:#3b82ce,stroke-width:1.5px
```

## Further Reading

- [Candidates](candidates.md): how candidate libraries are retrieved, preprocessed, repartitioned, and filtered before screening.
- [Screening Funnel](screening.md): how each per-site funnel locks its validation set, runs Stage 1 (LightGBM) and Stage 2 (PaiNN) active learning, and handles manifest-based idempotency.
