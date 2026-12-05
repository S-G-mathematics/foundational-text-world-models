# Experimental Methodology & Diagnostics

This document records the reported experimental methodology and diagnostics for FTWM in EggWorld. The public training and evaluation scripts are mock-data reference entry points, not a complete replication package. Checkpoints, raw run logs, and the transition dataset are not bundled; the numerical results below should be read as reported observations rather than freshly verified outputs.

## 1. Domain-Adaptive Pre-Training (DAPT)
We fine-tuned the `microsoft/phi-1_5` (1.3B parameter) model strictly on 10,000 synthetically generated transition triples from the `EggWorldEnv` simulator. 
- **Method:** LoRA applied to `Wqkv` and `out_proj`.
- **Hyperparameters:** Rank $r=16$, $\alpha=32$, Learning Rate $5 \times 10^{-4}$.
- **Objective:** Causal Language Modeling on `"{state} Action: {action}. Result: {next_state}"` strings.

## 2. Phase 0: Semantic Manifold Validation
Before attempting planning, we evaluated if the frozen embeddings formed a mathematically viable "semantic manifold" $\mathcal{M}_{egg}$.
- **Intrinsic Dimension ($d^*$):** Evaluated using the TwoNN estimator. We found $d^* = 13.62$. Because the true physical state space is 8-dimensional, $d^* > 12$ violated our theoretical upper bound, indicating the manifold remained overly complex.
- **Action Discriminability ($\Delta_{\min}$):** Achieved $0.0827$, passing our separability threshold.

## 3. Training the Neural Modules
The **Denoiser** ($D_\phi$) and **Perturbation Engine** ($f_\psi$) were trained independently.
- **Denoiser:** Trained as a Denoising Autoencoder with $\sigma=0.02$ noise. Converged in 5 epochs with a final RMS reconstruction error $\varepsilon_D \approx 0.0913$.
- **Perturbation Engine:** Converged in 10 epochs with a final RMS displacement error $\varepsilon_f \approx 0.0740$.

*Note on Contrastive Loss:* An attempted contrastive margin loss during training collapsed to zero variance ($4.8 \times 10^{-5}$), meaning the margin was never violated, offering no meaningful gradient signal to separate states further.

## 4. The Physics Probe
To answer whether physical states are extractable from the latents, we trained a simple 2-layer MLP (`PhysicsProbe`) to predict $\alpha_w$ (white denaturation) and $\alpha_y$ (yolk denaturation) directly from the $2048$-dimensional embeddings.
- **Result:** $R^2 \approx 0.93$. The physical information *is* encoded in the manifold.

## 5. End-to-End Planning & The Decoupling
The Cross-Entropy Method (CEM) planner executed 1,000 parallel rollouts over a horizon $H=12$, selecting actions to maximize cosine similarity to a text-encoded goal.
- **Latent Success:** The planner achieved high utility, converging to action sequences that ended very near the target vector in latent space ($\sim 0.99$ cosine similarity).
- **Physical Failure:** When executing the "optimal" latent sequence in the true simulator, the final state drastically diverged from the goal. Max accumulated drift $e_H$ reached 11.8.

### Conclusion
The denoiser's contraction factor $L_D$ effectively exceeded 1, meaning errors compounded exponentially at each step. The embeddings decoupled: they looked correct semantically but were broken physically.
