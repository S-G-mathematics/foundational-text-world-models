# Foundational Text World Models (FTWM)

> **"When Embedding Similarity Fails as Physical Similarity: A Study of Latent Planning in Domain-Adapted Language Models"**

This repository contains the reference implementation and experimental code for the **Foundational Text World Models (FTWM)** architecture applied to the EggWorld domain. 

## Research at a glance

| Diagnostic | Recorded result in EggWorld |
| --- | --- |
| Physics probe on the learned representation | R² ≈ 0.93 |
| Latent planner's similarity to its goal | Cosine similarity ≈ 0.99 |
| Physical execution of the chosen action sequence | Can miss the physical target entirely |

**Finding:** physical state information can be decodable from embeddings without their geometry supporting reliable action planning. These are domain-specific reported diagnostics; this repository provides structural reference code, not a verified end-to-end reproduction of every training run.

[Experimental methodology](EXPERIMENTS.md) · [Training](train.py) · [Evaluation](evaluate.py)

## Overview
Large language models encode vast world knowledge, but exploiting this for multi-step planning is bottlenecked by the autoregressive generation of text sequences. FTWM proposes a cognitive architecture that reframes planning as **geometric navigation over a continuous semantic manifold** defined by a frozen, domain-adapted LLM.

Rather than generating text, FTWM uses a lightweight MLP perturbation engine to step through the latent space, and a Denoiser Autoencoder to project back onto the valid state manifold. Planning is executed via the Cross-Entropy Method (CEM) entirely in $\mathbb{R}^d$.

## Repository Structure

```
FTWM/
├── ftwm/
│   ├── env/
│   │   └── eggworld.py      # Thermodynamic EggWorld simulator
│   ├── core/
│   │   ├── perception.py    # Frozen Phi-1.5 LLM Encoder Wrapper
│   │   └── modules.py       # Perturbation Engine, Denoiser, Physics Probe
│   └── planning/
│       └── cem.py           # Latent-space Cross-Entropy Method Planner
├── EXPERIMENTS.md           # Detailed breakdown of diagnostics & decoupling
├── train.py                 # Structural training loop for neural modules
├── evaluate.py              # E2E planning evaluation and decoupling demo
└── requirements.txt         # Python dependencies
```

## Quickstart (Reference Code)

Install the required dependencies:
```bash
pip install -r requirements.txt
```

You can run the structural reference loops to see how the system is wired together:

**Training the Modules:**
```bash
python train.py
```

**Executing Latent CEM Planning:**
```bash
python evaluate.py
```

## The Latent-Physical Decoupling Phenomenon

**Critical Finding:** While Domain-Adaptive Pre-Training (DAPT) structures the LLM's embedding space enough to make semantic concepts separable, our CEM planner illustrates a limitation in this domain. The planner routinely finds latent paths achieving extremely high cosine similarity to the goal ($\sim 0.99$), but upon executing the identical action sequence in the true physical simulator, the resulting physical state can miss the goal (e.g., $0.00\%$ yolk denaturation for a "JAMMY YOLK" target). 

This case illustrates that **high cosine similarity in LLM embedding space does not guarantee physical proximity or causal correctness**, revealing a critical failure mode for latent-space procedural planning.

See `EXPERIMENTS.md` for full experimental methodology and diagnostics.
