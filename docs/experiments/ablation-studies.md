# Ablation Studies: SOTA-Grounded Hyperparameter Sweeps for 4B Tool-Calling RL

> **Status:** Reference document — configs ready at `config/ablations/*.yaml`
> **Literature last updated:** 2026-07-02

## Overview

Three high-priority ablation studies grounded in SOTA tool-calling RL literature for small language models (4B scale). Total: **10 runs**, each independent.

| Study | Parameter | Values | Runs | Literature Source |
|-------|-----------|--------|------|-------------------|
| **A. KL Coefficient β** | `kl_coef` | `0`, `0.01`, `0.04`, `0.1` | 4 | TRL v0.19+ defaults to β=0; DAPO removes KL entirely |
| **B. Group Size G** | `num_generations` | `5`, `8`, `16` | 3 | NeMo/verl docs: G=8 minimum consensus |
| **C. Reward Sampling Prob p** | `p_sample` | `0.3`, `0.5`, `0.7` | 3 | RC-GRPO-specific; no ablation in published paper |

---

## Why These Three?

### A. KL Coefficient β — The Default Changed Under Us

**Literature consensus (2026):** The KL regularization term in GRPO is "not essential." TRL v0.19+ defaults to β=0. DAPO (arXiv 2504.05722) removes KL entirely, relying only on the clipped surrogate objective. OpenReasonerZero follows suit.

Our current β=0.1 comes from the RC-GRPO paper (Appendix C). However, RC-GRPO's **reward token conditioning** already injects structured exploration diversity — this may provide all the regularization we need, making the KL penalty redundant (or even harmful).

**Config values:**
- `β=0.0` — Pure reward maximization (DAPO-style). Tests whether KL is needed at all.
- `β=0.01` — Minimal KL. Tiny penalty to prevent extreme drift.
- `β=0.04` — TRL pre-v0.19 default. Moderate regularization.
- `β=0.1` — Current baseline from RC-GRPO paper.

**Hypothesis:** β=0 or β=0.01 will match or beat β=0.1 for tool-calling accuracy, because the reward token diversity injection already constrains the policy.

---

### B. Group Size G — We're Below Consensus Minimum

**Literature consensus:** GRPO works poorly with G < 8 because advantage estimates are too noisy (verified by TRL docs, NeMo guides, verl docs). Larger G reduces variance in the group-normalized advantages.

Our current G=5 (from RC-GRPO paper) is below the consensus minimum of G=8.

**Config values:**
- `G=5` — Current baseline.
- `G=8` — Consensus minimum. Expect better gradient signal.
- `G=16` — Consensus recommended for larger models. May be overkill for 4B + 4bit.

**Hypothesis:** G=8 will show steeper accuracy improvement in later epochs vs. G=5. G=16 may suffer from diminishing returns given the reward token conditioning already stabilizes training.

**Memory note:** G=16 may risk OOM. The config sets `gpu_memory_utilization=0.7` and `vllm_gpu_memory_utilization=0.25` for this run. If OOM occurs, fall back to G=8.

---

### C. Reward Sampling Probability p — Unexplored in RC-GRPO

**Literature:** This is specific to RC-GRPO (not present in vanilla GRPO). The paper fixes `p=0.5` with no ablation. p controls what fraction of reward tokens in each group are "high-reward" (positive trajectory) vs. uniform random.

- `p=0.3` → More exploration (fewer high-reward tokens → broader search)
- `p=0.5` → Current baseline (balanced)
- `p=0.7` → More exploitation (more high-reward tokens → focus on successful trajectories)

**Hypothesis:** For a 4B model, p=0.3 may converge slower but find a better final policy (more exploration needed for small models). p=0.7 may converge faster but peak lower.

---

## How to Run

### Prerequisites
1. Ensure `Qwen3_(4B)_GRPO_ToolCalling.ipynb` has the `ABLATION_CONFIG` env var override (see notebook modification notes below)
2. Set `MODE=rc_grpo` in the notebook
3. Ensure the RC-GRPO dataset is generated (`python scripts/generate_stage2_dataset.py`)

### Running a Single Ablation

```bash
# Set the config path
export ABLATION_CONFIG=config/ablations/beta_0.yaml

# Run the notebook (MODE=rc_grpo)
jupyter nbconvert --to notebook --execute Qwen3_(4B)_GRPO_ToolCalling.ipynb \
  --output outputs/ablation_beta_0.ipynb \
  --ExecutePreprocessor.env.ABLATION_CONFIG=config/ablations/beta_0.yaml
```

Each run automatically logs to W&B with tags `ablation-{study}-{value}` and saves checkpoints to `outputs/ablation-{study}-{value}/`.

### Collecting Results

After all runs complete, extract final eval accuracy and reward statistics from W&B or checkpoint logs. See the template at the end of this document.

---

## Config Files

### config/ablations/beta_0.yaml
```yaml
# KL coefficient β = 0 (DAPO-style, pure reward maximization)
grpo:
  kl_coefficient: 0.0
  adaptive_beta: false
```

### config/ablations/beta_001.yaml
```yaml
# KL coefficient β = 0.01 (minimal regularization)
grpo:
  kl_coefficient: 0.01
  adaptive_beta: false
```

### config/ablations/beta_004.yaml
```yaml
# KL coefficient β = 0.04 (TRL pre-v0.19 default)
grpo:
  kl_coefficient: 0.04
  adaptive_beta: false
```

### config/ablations/beta_01.yaml
```yaml
# KL coefficient β = 0.1 (RC-GRPO paper baseline)
grpo:
  kl_coefficient: 0.1
  adaptive_beta: false
```

### config/ablations/g_5.yaml
```yaml
# Group size G = 5 (RC-GRPO paper baseline)
training:
  num_generations: 5
```

### config/ablations/g_8.yaml
```yaml
# Group size G = 8 (consensus minimum)
training:
  num_generations: 8
vllm:
  gpu_memory_utilization: 0.7
  vllm_gpu_memory_utilization: 0.25
```

### config/ablations/g_16.yaml
```yaml
# Group size G = 16 (consensus recommended)
training:
  num_generations: 16
vllm:
  gpu_memory_utilization: 0.7
  vllm_gpu_memory_utilization: 0.25
```

### config/ablations/p_03.yaml
```yaml
# Reward sampling probability p = 0.3 (more exploration)
rc_grpo:
  high_reward_probability: 0.3
```

### config/ablations/p_05.yaml
```yaml
# Reward sampling probability p = 0.5 (balanced, baseline)
rc_grpo:
  high_reward_probability: 0.5
```

### config/ablations/p_07.yaml
```yaml
# Reward sampling probability p = 0.7 (more exploitation)
rc_grpo:
  high_reward_probability: 0.7
```

---

## Notebook Modification Required

For the config files to work, the notebook needs an `ABLATION_CONFIG` env var override mechanism. Add this block after `TRAIN_CONFIG` is defined (around cell 23 in the notebook):

```python
# === Ablation config overlay ===
# If ABLATION_CONFIG env var is set, overlay its values on TRAIN_CONFIG
_ablation_config_path = os.environ.get("ABLATION_CONFIG")
if _ablation_config_path and Path(_ablation_config_path).exists():
    import yaml
    with open(_ablation_config_path) as f:
        ablation_overrides = yaml.safe_load(f)
    # Deep-merge into TRAIN_CONFIG
    for section, params in ablation_overrides.items():
        if section in TRAIN_CONFIG:
            TRAIN_CONFIG[section].update(params)
        else:
            TRAIN_CONFIG[section] = params
    print(f"Applied ablation config: {_ablation_config_path}")
    print(f"  Overrides: {ablation_overrides}")
```

This enables all 10 config files to work without modifying the training loop for each run.

---

## Results Collection Template

After all runs finish, fill in this table:

### KL β Sweep
| β | Eval Acc | Reward Mean | Reward Std | Wall Time | Epochs |
|---|----------|-------------|------------|-----------|--------|
| 0.0 | | | | | |
| 0.01 | | | | | |
| 0.04 | | | | | |
| 0.1 | | | | | |

### Group Size G Sweep
| G | Eval Acc | Reward Mean | Reward Std | Wall Time | Epochs |
|---|----------|-------------|------------|-----------|--------|
| 5 | | | | | |
| 8 | | | | | |
| 16 | | | | | |

### Sampling Prob p Sweep
| p | Eval Acc | Reward Mean | Reward Std | Wall Time | Epochs |
|---|----------|-------------|------------|-----------|--------|
| 0.3 | | | | | |
| 0.5 | | | | | |
| 0.7 | | | | | |

---

## Appendix: Literature References

| Paper | Citation | Key Finding |
|-------|----------|-------------|
| RC-GRPO | arXiv 2503.13730 | Reward-conditioned token injection for tool-use diversity |
| DAPO | arXiv 2504.05722 | Removes KL, uses asymmetric clip, dynamic sampling |
| TRL v0.19+ | huggingface.co/docs/trl | β=0 default for GRPO; group size docs |
| NeMo GRPO Guide | NVIDIA docs | G=8 minimum practical guidance |
| FG-ExPO | arXiv 2505.11403 | Accuracy-conditioned β scaling (evaluated, rejected for our use) |

---

## Appendix: Future Studies (Not Yet Scheduled)

After completing the high-priority triplet above, consider:

| Study | Source | Effort | Expected Impact |
|-------|--------|--------|-----------------|
| Progressive max turns | EMTIR-GRPO (ACL 2026) | Medium | Broader early exploration |
| Entropy-aware token reweighting | ResT (arXiv 2509.21826) | High | Upweight reasoning tokens |
| Dense composite reward | MENTOR (arXiv 2510.18383) | High | Better signal for small LMs |
| Dynamic sample queue | Tool-R1 (arXiv 2509.12867) | Medium | Reduces online sampling cost |
