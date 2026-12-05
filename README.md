# Foundational Text World Models

**Latent-space planning, learned dynamics, and physical consistency**

Can a language model's embedding space serve as a state space for physical planning? FTWM explores this question in EggWorld, a small thermodynamic simulator. The approach learns action-conditioned latent transitions, projects predictions back toward the learned manifold, and searches for action sequences with the Cross-Entropy Method (CEM).

## Research question and evidence

The recorded EggWorld experiments expose a distinction between *decoding* physical information and *planning* with it.

| Diagnostic | Reported observation |
| --- | --- |
| Domain adaptation | 10,000 synthetic transition triples; Phi-1.5 with LoRA |
| Physical-state probe | R² ≈ 0.93 |
| Latent planning | Goal cosine similarity ≈ 0.99 |
| Physical rollout | Can fail to reach the requested physical state |
| Accumulated rollout drift | Reported maximum of 11.8 at the evaluated horizon |

**Interpretation:** a representation can preserve information about physical state while its geometry and learned dynamics fail to support reliable multi-step control. High embedding similarity is not a substitute for physical execution.

These figures are reported diagnostics from [EXPERIMENTS.md](EXPERIMENTS.md), not independently verified results of the current public checkout. The public entry points use mock tensors; trained checkpoints and a complete raw experimental run are not bundled.

## Architecture

```mermaid
flowchart LR
    S["Physical state"] --> E["Frozen language-model encoder"]
    E --> Z["Latent state"]
    Z --> T["Action-conditioned transition"]
    T --> D["Denoising projection"]
    D --> C["CEM action search"]
    C --> R["Physical rollout"]
    R --> V["Goal and drift diagnostics"]
```

| Component | Implementation |
| --- | --- |
| Physical dynamics | [EggWorld simulator](ftwm/env/eggworld.py) |
| Representation | [Perception encoder](ftwm/core/perception.py) |
| Learned dynamics | [Transition, denoiser and physics probe](ftwm/core/modules.py) |
| Planning | [Cross-Entropy Method](ftwm/planning/cem.py) |

## Run the reference implementation

```bash
git clone https://github.com/S-G-mathematics/foundational-text-world-models.git
cd foundational-text-world-models
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
python evaluate.py
```

The training script demonstrates the optimization loops on random latent tensors. The evaluation script demonstrates CEM on randomly initialized modules and mock start/goal vectors. Neither command reproduces the reported domain-adaptation experiment or validates a physical rollout.

## Next research steps

- Preserve the generated transition dataset, trained parameters, and experiment configurations.
- Evaluate physical-goal success alongside embedding similarity using held-out starts and goals.
- Compare against an oracle physical-state planner and a text-space baseline.
- Measure drift by horizon and test whether a learned correction genuinely contracts errors.

[Experimental methodology and reported diagnostics](EXPERIMENTS.md) · [Training code](train.py) · [Planning demo](evaluate.py)
