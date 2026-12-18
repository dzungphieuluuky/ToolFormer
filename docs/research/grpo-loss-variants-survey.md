# GRPO Loss Function Variants Survey

> **Date:** 2026-07-02 | **Scope:** Exhaustive catalog of GRPO loss variants beyond vanilla GRPO, dr.GRPO, and DAPO  
> **Sources:** 7 parallel research workers, 30+ papers, 10+ open-source frameworks

---

## Executive Summary

The GRPO loss landscape has exploded since DeepSeek-R1. We catalog **40+ distinct variants** organized into 9 mechanism families. The most practically relevant for our 4B tool-calling project are:

1. **TRL's built-in loss types** (8 available: grpo, dapo, dr_grpo, bnpo, cispo, sapo, luspo, vespo)
2. **CISPO** — clips importance-sampling weights instead of advantage-ratios, preserving gradient flow to low-probability "fork tokens" (critical for tool-call syntax)
3. **GTPO** — conflict-aware gradient correction protects shared formatting tokens from contradictory gradients (directly relevant to tool-calling)
4. **F-GRPO** — focal weighting down-weights easy prompts, composable on top of any GRPO variant
5. **λ-GRPO** — one learnable parameter unifies GRPO/DAPO/Dr.GRPO, no extra compute
6. **REAL** — replaces policy gradient with binary cross-entropy classification, bounded gradients for small models
7. **GRAIL** — gradient-activation saliency identifies which tokens actually matter, no external PRM

---

## A. TRL Built-in `loss_type` Values (8 types)

These are available in `GRPOConfig.loss_type` on TRL `main` branch:

| loss_type | Normalization | Clipping | Paper | Status |
|-----------|--------------|----------|-------|--------|
| **`grpo`** | Per-sequence: `1/|o_i|` | Standard PPO clip `[1-ε, 1+ε]` | DeepSeekMath (2402.03300) | Published |
| **`dapo`** (default) | Total active tokens in global batch: `1/Σ|o_i|` | Clip-Higher: `[1-ε, 1+ε_high]` | DAPO (2503.14476) | Published |
| **`dr_grpo`** | Global constant: `1/(L·G)` | Standard PPO clip | Dr. GRPO (2503.20783) | Published |
| **`bnpo`** | Active tokens in local batch only | Standard PPO clip | TRL-original | Published |
| **`cispo`** | Same as DAPO | Clips IS weights (detached) instead of advantage-ratio | MiniMax-M1 (2506.13585) | Published |
| **`sapo`** | Same as GRPO | Soft sigmoid gate: `sigmoid(τ·(r-1))·4/τ` | SAPO (2511.20347) | Published |
| **`luspo`** | Per-sequence loss × length | Standard PPO clip (sequence-level) | LUSPO (2602.05261) | Published |
| **`vespo`** | Same as DAPO | Asymmetric Gamma weighting `W^k·exp(λ·(1-W))` | VESPO (2602.10693) | Published |

### Mathematical Formulations

**Common base** (for grpo/dapo/dr_grpo/bnpo):
```
l_{i,t} = min(r_{i,t}(θ)·Â_i, clip(r_{i,t}(θ), 1-ε, 1+ε)·Â_i)
```

**CISPO** (clips IS weights, stop-gradient):
```
clamped = clamp(exp(log_ratio), max=ε_high).detach()
l_{i,t} = -clamped · Â_i · log π_θ(o_{i,t})
```

**SAPO** (soft sigmoid gate):
```
f(r, τ) = sigmoid(τ·(r-1)) · 4/τ
l_{i,t} = -f(r_{i,t}, τ_pos/neg) · Â_i
```

**VESPO** (Gamma weighting):
```
W(τ) = π_θ(τ)/μ(τ)
φ(W) = W^k · exp(λ·(1-W))
L = -E[ φ(W) · A · log π_θ(τ) ]
```

### Loss Aggregation by Type

| loss_type | Aggregation formula |
|-----------|-------------------|
| `grpo`, `sapo` | `(per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1)` → `.mean()` |
| `bnpo` | `(per_token_loss * mask).sum() / mask.sum().clamp(min=1)` |
| `dr_grpo` | `(per_token_loss * mask).sum() / (B * max_completion_length)` |
| `dapo`, `cispo`, `vespo` | `(per_token_loss * mask).sum() / normalizer` where `normalizer = num_items_in_batch / num_processes` |
| `luspo` | `(per_token_loss * mask.sum(1, keepdim=True)).mean()` |

---

## B. Clipping Mechanism Variants

### 1. CISPO — Clipped Importance Sampling PO
**Paper:** MiniMax-M1 (2506.13585) | **TRL:** `loss_type="cispo"` | **Also in:** NeMo, PyTorch RL, AgileRL, Liger Kernel, ms-swift

**Key innovation:** Clips the importance-sampling WEIGHT as a detached coefficient, not the ratio-advantage product. Gradient always flows through `log π_θ`, preserving updates on low-probability "fork tokens" critical for reasoning.

**Formula:**
```
l_{i,t} = -clamp(r_t, max=ε_high).detach() · Â_i · log π_θ(o_t)
```

**Why it matters for tool-calling:** Function names, argument keys, and XML tags are low-probability tokens that need gradient updates. Standard PPO clipping zeros their gradient when they fall outside the clip range.

---

### 2. ABC-GRPO — Adaptive-Boundary-Clipping GRPO
**Paper:** Liu & Chen (2601.03895) | **TRL:** ❌ Not implemented

**Key innovation:** 4 unconditional clipping boundaries (one per quadrant of advantage×ratio space) instead of GRPO's 2 conditional boundaries.

**Formula:**
```
r_{i,t} = clip(r_{i,t}, 1-ε₂, 1+ε₁)  if Â_i > 0
          clip(r_{i,t}, 1-ε₄, 1+ε₃)  if Â_i ≤ 0
```

**Why it matters:** GRPO's original clipping leaves two quadrants unprotected (where Â>0,r<1 and Â<0,r>1).

---

### 3. DAPO — Asymmetric Clip-Higher
**Paper:** Yu et al. (2503.14476) | **TRL:** `loss_type="dapo"` | **Default in TRL**

**Formula:** `clip(r, 1-ε_low, 1+ε_high)` where `ε_low=0.2, ε_high=0.28`

**Why it matters:** Allows more aggressive increase for good actions while constraining decrease.

---

## C. Advantage Estimation & Normalization Variants

### 4. Dr. GRPO — Mean-only Normalization
**Paper:** Liu et al. (2503.20783) | **TRL:** `loss_type="dr_grpo"`

**Formula:** `Â_i = r_i - μ_group` (no std division)

**Why it matters:** Removes bias from low-variance groups where std normalization inflates advantages.

---

### 5. λ-GRPO — Learnable Token Preferences
**Paper:** Wang et al. (2510.06870) | **TRL:** ❌ | **Code:** GitHub

**Key innovation:** One learnable parameter λ adaptively controls token-level weighting. Unifies GRPO/DAPO/Dr.GRPO as special cases.

**Results:** +1.9% (1.5B), +1.0% (3B), +1.7% (7B) over GRPO on Qwen2.5.

---

### 6. REINFORCE++ — Global Batch Normalization
**Paper:** Hu (2501.03262) | **TRL:** Via `--advantage_estimator` | **Also in:** OpenRLHF, ms-swift

**Formula:** `Â = r - mean(r_batch)` (global, not per-group)

**Why it matters:** Eliminates per-group overfitting, more robust for diverse prompts.

---

### 7. RLOO — Leave-One-Out Baseline
**Paper:** Ahmadian et al. (2402.14740) | **TRL:** `advantage_estimator="rloo"`

**Formula:** `Â_i = r_i - (1/(G-1)) Σ_{j≠i} r_j`

**Why it matters:** Unbiased baseline because current sample is excluded.

---

### 8. MAD GRPO — Median Absolute Deviation
**Source:** HuggingFace blog (2026) | **TRL:** ❌

**Formula:** `Â_i = (R_i - m) / (1.4826 × median(|R_j - m|) + ε)` where `m = median(R)`

**Why it matters:** More robust to outliers than std. Addresses Dr. GRPO's verbosity bias while retaining per-token normalization.

---

### 9. Mirror GRPO — KL to Previous Iterate
**Paper:** Mroueh (2503.06639) | **TRL:** ❌

**Formula:** KL penalty to previous iterate `π_{n-1}` instead of frozen reference `π_ref`

**Theoretical guarantee:** Monotonic improvement, convergence to PoS=1.

---

## D. Token-Level Policy Reshaping

### 10. CW-GRPO — Covariance-Weighted GRPO
**Paper:** ACL 2026 (2605.11538) | **TRL:** ❌

**Key innovation:** Hyperparameter-free Gaussian kernel weighting based on covariance between log-probs and advantages.

**Formula:**
```
c_{i,t} = Cov(log π_{i,t}, Â_{i,t})
w̃_{i,t} = exp(-c²_{i,t} / 2σ²) / Z
```

**Why it matters:** Automatically filters extreme-covariance tokens without tuning.

---

### 11. GRAIL — Gradient-Reweighted Advantages
**Paper:** declare-lab (2026) | **TRL:** ❌ | **Code:** GitHub

**Key innovation:** Gradient-activation saliency assigns larger advantage to tokens that locally determine the final answer.

**Formula:** `w_{i,t} = saliency(o_{i,t}) / mean(saliency)`

**Results:** +3.60% average across Qwen3-4B/8B on 6 math benchmarks.

**Why it matters for tool-calling:** Argument tokens and function name tokens are the "pivotal" ones — saliency can identify them without external PRM.

---

### 12. GTPO — Conflict-Aware Gradient Correction
**Paper:** Simoni et al. (2508.03772) | **TRL:** Pending (issue #5226) | **Code:** GitHub

**Key innovation:** Identifies tokens shared across positive/negative responses (formatting, brackets), shields them from contradictory gradients.

**Formula:**
```
λ_{i,t} ∈ {0, 1, 2}  [conflict mask: 0=shared, 1=unique-pos, 2=unique-neg]
```

**Results:** +10pp on GSM8K/MATH, +75pp on AIME@64 vs GRPO. No reference model needed.

**Why it matters for tool-calling:** XML tags, function names, brackets appear in both correct and incorrect trajectories. GTPO protects them.

---

### 13. F-GRPO — Focal-Weighted GRPO
**Paper:** ICLR 2026 (2602.06717) | **TRL:** ❌

**Key innovation:** Difficulty-aware advantage scaling using focal weight `g(x)` based on per-prompt pass rate. Orthogonal to any group-relative method.

**Formula:** `g(x) = (1-p)^γ` where p = per-prompt success rate

**Results:** Qwen2.5-7B: pass@256 64.1→70.3. At N=8, matches GRPO at N=32.

**Why it matters:** Can be stacked on top of RC-GRPO for free.

---

### 14. ResT — Reshaping Token-Level Policy Gradients
**Paper:** 2509.21826 | **TRL:** ❌ | **Code:** GitHub

**Key innovation:** Entropy-informed token reweighting for tool-use. Progressively upweights reasoning tokens.

**Results:** 4B model surpasses GPT-4o by 4.11% on BFCL single-turn.

**Why it matters:** Directly designed for tool-calling at 4B scale.

---

## E. Trajectory-Level & Importance Sampling

### 15. TIC-GRPO — Trajectory-level Importance Correction
**Paper:** Pang et al. (2508.02833) | **TRL:** ❌

**Key innovation:** Replaces token-level IS with single trajectory-level ratio. Unbiased gradient. First convergence proof for GRPO.

**Formula:** `ρ_traj = π_θ(o_i|q) / π_θ_old(o_i|q)` + up-only clipping

---

### 16. GSPO — Group Sequence Policy Optimization
**Paper:** Zheng et al. (2507.18071) | **TRL:** Via `importance_sampling_level="sequence"` | **Also in:** ms-swift, verl, OpenRLHF

**Formula:** `w = [π_θ(y|x) / π_θ_old(y|x)]^{1/|y|}` (length-normalized geometric mean)

**Why it matters:** Token-level IS accumulates high variance in long sequences. Sequence-level IS is more stable for MoE architectures.

---

### 17. GMPO — Geometric Mean PO
**Paper:** 2507.20673 | **TRL:** Experimental (`experimental.gmpo`)

**Key innovation:** Geometric mean of token-level importance ratios instead of arithmetic. More numerically stable.

---

## F. KL Penalty Alternatives

### 18. DAPO — Reference-Free
**TRL:** `loss_type="dapo"` + `use_kl_loss=False`

**Key innovation:** Removes KL entirely. Relies only on clipping for stability.

---

### 19. Two-KL — Mixed Reference + Mirror
**Paper:** WARD paper (y4y7fvcR8W)

**Formula:** `α · KL(π_θ || π_ref) + (1-α) · KL(π_θ || π_{n-1})`

**Why it matters:** Combines regularization to both reference and previous iterate.

---

### 20. Unbiased KL
**TRL:** `use_bias_correction_kl=True`

**Paper:** DeepSeek-V3.2 (2512.02556)

**Key innovation:** IS-corrected KL estimator that accounts for the fact that KL samples come from the optimized policy, not the reference.

---

## G. Classification-Based Alternatives

### 21. REAL — Rewards as Labels
**Paper:** Zhai et al. (2602.05630) | **TRL:** ❌

**Key innovation:** Replaces policy gradient with binary cross-entropy. Treats verifiable rewards as categorical labels.

**Formula:** `L = -E[ log σ(r_i · logit_i) ]`

**Results:** 1.5B: +6.7% avg Pass@1 over DAPO. 7B: +6.2% over DAPO.

**Why it matters:** Bounded gradients prevent explosion for 4B models. Simple classification loss.

---

### 22. CAPO — Curvature-Aware PO
**Paper:** Melo et al. (2510.00819), ICLR 2026

**Key innovation:** Tracks second-order geometry. Masks samples with unstable curvature. 30× sample efficiency improvement.

---

## H. Variance Regularization

### 23. R²VPO — Ratio-Variance Regularized PO
**Paper:** Luo et al. (2601.03320) | **TRL:** ❌

**Key innovation:** Replaces hard clipping with variance constraint on importance ratio. Enables off-policy replay.

**Formula:** `min_θ E[ r_t(θ)·A_t - α·Var(r_t(θ)) ]`

**Results:** 17% improvement over GRPO, 50% fewer rollouts.

**Why it matters:** Off-policy replay is ideal for tool-calling where past trajectories contain valuable edge cases.

---

## I. Tool-Calling Specific

### 24. RC-GRPO — Reward-Conditioned GRPO (our method)
**Paper:** Zhong et al. (2602.03025) | **TRL:** ❌ (custom)

**Key innovation:** Reward token injection guarantees within-group variance even with binary rewards.

**Results:** Surpasses all closed-source on BFCLv4 multi-turn with Qwen-2.5-7B.

---

### 25. Fission-GRPO — Error Recovery
**Paper:** ACL 2026 (2601.15625) | **TRL:** ❌

**Key innovation:** Converts failed trajectories into training instances via error simulator + recovery rollouts.

**Results:** BFCL v4: +4% over GRPO, +5.7% error recovery.

---

### 26. EGPO — Entropy-Enhanced GRPO for Function Calling
**Paper:** 2508.05118 | **TRL:** ❌ | **Code:** GitHub

**Key innovation:** Entropy of CoT integrated into advantage: `A = A_GRPO + β·clip(H(π), δ)`

**Results:** 86.02% on BFCL v2. 4B surpasses GPT-4o.

---

### 27. ARPO — Agentic Reinforced PO
**Paper:** ICLR 2026 (2507.19849) | **TRL:** ❌

**Key innovation:** Entropy spikes after tool calls trigger adaptive step-level rollout sampling.

**Results:** 4-6% over GRPO, 50% fewer tool calls.

---

### 28. AWPO — Advantage-Weighted PO
**Paper:** 2512.19126 | **TRL:** ❌

**Key innovation:** Variance-aware gating admits reasoning signals only when statistically informative.

**Results:** 4B: 52.12% BFCL full, matches/exceeds 8B models.

---

## J. Other Notable Variants

| # | Method | Paper | Key Innovation | TRL? |
|---|--------|-------|---------------|------|
| 29 | **GPG** | 2504.02546 (ICLR 2026) | Returns to REINFORCE — no surrogate, no IS, no clipping, no KL | Via `--advantage_estimator` |
| 30 | **2-GRPO** | 2510.00977 | Group size G=2 suffices (GRPO secretly equals DPO) | ❌ |
| 31 | **NGRPO** | 2509.18851 | Virtual max-reward sample for homogeneous groups | ❌ |
| 32 | **VAPO** | 2504.05118 (ByteDance) | Adds back value model — highest AIME score (60.4) | ❌ |
| 33 | **EdgeGRPO** | 2507.21848 | Entropy-driven advantage + guided error correction | ❌ |
| 34 | **SGPO** | 2505.11595 | Step-wise judge model for all-negative groups | ❌ |
| 35 | **CPPO** | 2503.22342 (NeurIPS 2025) | Prunes low-advantage completions — 7.98× speedup | ❌ |
| 36 | **DA-GRPO** | 2512.06337 | Sequence-level gradient rectification + off-policy augmentation | ❌ |
| 37 | **GRPO-SG** | 2511.00066 | Sharpness-guided token weights from logit confidence | ❌ |
| 38 | **A-GRAE** | 2602.05548 | Asymmetric suppression + curriculum progression | ❌ |
| 39 | **AsymGRPO** | 2604.04894 | Decoupled β for positive/negative channels | ❌ |
| 40 | **MO-GRPO** | 2509.22047 | Per-objective z-score before aggregation | ❌ |

---

## Summary: What's Available in TRL (Our Framework)

| Feature | loss_type / Config | Mathematical Change |
|---------|-------------------|---------------------|
| **GRPO** | `loss_type="grpo"` | Per-sample 1/\|o_i\|, symmetric clip, KL penalty |
| **DAPO** | `loss_type="dapo"` | Token-level 1/Σ\|o_i\|, clip-higher, no KL |
| **Dr. GRPO** | `loss_type="dr_grpo"` | Constant 1/(L·G), no std in advantage |
| **BNPO** | `loss_type="bnpo"` | Local batch token normalization |
| **CISPO** | `loss_type="cispo"` | Detached IS-weight clipping |
| **SAPO** | `loss_type="sapo"` | Soft sigmoid gate |
| **LUSPO** | `loss_type="luspo"` | Sequence-level loss × length |
| **VESPO** | `loss_type="vespo"` | Gamma weighting |
| **RLOO** | `advantage_estimator="rloo"` | Leave-one-out baseline |
| **REINFORCE++** | `advantage_estimator=reinforce_plus_plus` | Global batch mean baseline |
| **GPG** | `advantage_estimator=gpg` | No surrogate, pure REINFORCE |
| **GSPO** | `importance_sampling_level="sequence"` | Sequence-level IS ratios |
| **DGPO** | `use_dgpo_dgae=True` | MAD-based advantage + difficulty weighting |
| **Off-policy mask** | `off_policy_mask_threshold` | Masks high-KL negative-advantage tokens |
| **Entropy mask** | `top_entropy_quantile` | Only trains on top-ρ entropy tokens |
| **KL correction** | `use_bias_correction_kl=True` | IS-corrected KL estimator |
| **Two-sided clip** | `delta` parameter | Upper-bound clip (INTELLECT-2) |

---

## Recommendations for Our RC-GRPO Project

### Immediate (use TRL's built-in options)
1. **Try `loss_type="cispo"`** — preserves gradient flow to low-probability tool-call tokens
2. **Try `loss_type="dapo"`** — token-level normalization, no KL, asymmetric clip
3. **Enable `use_bias_correction_kl=True`** — IS-corrected KL, more principled than raw KL
4. **Enable `top_entropy_quantile`** — only train on decision-critical tokens

### Research (require custom implementation)
1. **GTPO conflict masks** — protect shared tool-call formatting tokens from contradictory gradients
2. **F-GRPO focal weighting** — down-weight easy prompts, stackable on RC-GRPO
3. **GRAIL saliency** — identify which tokens actually determine tool-call correctness
4. **REAL classification loss** — simpler than PG for 4B models with binary rewards

### Composable (orthogonal to loss type)
1. **F-GRPO** — difficulty-aware advantage scaling, works with any GRPO variant
2. **Entropy mask** — top-ρ entropy token selection, plug-and-play
3. **Off-policy mask** — filter high-KL negative-advantage sequences
