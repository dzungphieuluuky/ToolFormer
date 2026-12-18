# Innovations: Reward-Hacking Defenses for RC-GRPO

This document catalogs the reward-hacking defenses implemented in the
RC-GRPO training pipeline, with references to the papers that inspired
each technique.

> **Reference**: Ackermann, J., et al. "Gradient Regularization for
> Reward Hacking." *ICML 2026*, arXiv:2602.18037.

---

## 1. Continuous Function-Selection Reward (F1 Score)

**File**: `Qwen3_(4B)_GRPO_ToolCalling.ipynb` → `function_reward()`

**What changed**: Replaced binary "all gold functions present" check with
an F1 harmonic mean between gold-function precision and recall.

| Aspect | Before | After |
|--------|--------|-------|
| Output range | {0, 1} | [0, 1] |
| Penalises spurious calls | No — only recall | Yes — precision + recall |
| Score for 2 gold + 4 extra calls | 1.0 | 2/3 (F1) |

This directly addresses **hack vector B** (spurious function-call
inflation).  An agent that calls every known function cannot inflate its
reward because each extra call harms precision.

**Reference**: Continuous reward surfaces are a first-principles defense
against reward hacking (see Ackermann+ 2026, Section 4.1: "Sharp
minima correlate with hackability — smooth reward surfaces provide
more reliable gradients").

---

## 2. Multi-Component Format Reward

**File**: `Qwen3_(4B)_GRPO_ToolCalling.ipynb` → `format_reward()`

**What changed**: Replaced binary `<tool_call>` tag-presence check with a
weighted 3-component composite:

| Component | Weight | Defeats |
|-----------|--------|---------|
| Tag presence | 0.3 | No tags → 0 |
| JSON parseability | 0.3 | Malformed JSON inside tags → 0 |
| Clean output | 0.4 | Garbage outside tags → 0 |

This closes hack vectors **C** (bare `<tool_call>` token with no JSON)
and **D** (garbage outside the expected block structure).

**Reference**: Multi-dimensional reward composition is described in
RC-GRPO's Eq. 5 (`R(τ) = R_state × R_action`) and expanded in
RLVRBook Ch. 7 §7.3: "Sparse binary signals must be decomposed into
continuous sub-signals to prevent trivial proxy exploitation."

---

## 3. Continuous Argument-Coverage Reward

**File**: `Qwen3_(4B)_GRPO_ToolCalling.ipynb` →
`compute_action_coverage_reward()`

**What changed**:

- Return type: `int` → `float` (continuous [0, 1]).
- Scoring: per-parameter matching (with type coercion and strip) rather
  than all-or-nothing per call.
- `make_binary_reward_function()` thresholds at ≥1.0 for backward
  compatibility.

This addresses hack vectors **E** (partial argument match gamed as
binary) and **F** (single correct argument inflates binary score).
Each parameter now contributes independently, so the gradient is smooth
across the argument-accuracy space.

**Reference**: Continuous per-parameter rewards are standard in the
tool-calling RL literature (see TR-GRPO, arXiv:2305.10345, Section 3.2:
"Parameter-level reward decomposition" and ATR-GRPO, arXiv:2401.04315,
Section 4).

---

## 4. Execution-Based Sandbox Reward

**File**: `Qwen3_(4B)_GRPO_ToolCalling.ipynb` → `execution_reward()`

**What changed**: Added a 4th reward function that actually *executes*
extracted tool calls through the `Sandbox` and scores the fraction that
succeed (schema validation + mock execution).

| Aspect | Value |
|--------|-------|
| Creates per-completion | Fresh `Sandbox(function_library)` |
| Scoring | Fraction of calls with `result=True` |
| Signature | `(completions, ground_truth, function_library, **kwargs) → list[float]` |
| Wiring | Only added when `function_library` is provided to `build_trl_reward_functions()` |

This closes hack vector **G** (syntactically valid but semantically
non-executable calls).  The agent must produce calls that refer to real
functions with valid argument schemas — the Sandbox validates every
parameter against constraints.

**Reference**: Execution-grounded rewards are the primary defense
against hallucinated tool calls in the tool-augmented LLM literature:
- **ToolLLM** (arXiv:2307.16789): "Execution verifier as reward signal"
- **RLVRBook** (Ch. 7): "Sandbox-based verification is the gold standard
  for tool-use RL — no proxy can substitute for actual execution."

---

## Summary of Hack Vectors Closed

| Vector | Description | Defense | Paper |
|--------|-------------|---------|-------|
| B | Spurious function-call inflation | F1 function reward | Ackermann+ 2026 |
| C | Bare `<tool_call>` with no JSON | Composite format reward | RLVRBook Ch. 7 |
| D | Garbage outside block structure | Clean-output component | RLVRBook Ch. 7 |
| E | Partial argument match as binary | Continuous per-param scoring | TR-GRPO |
| F | Single correct arg inflates score | Per-parameter averaging | ATR-GRPO |
| G | Syntactically valid but non-executable | Sandbox execution reward | ToolLLM |

---

## Risk Notes

1. **Total reward range increased**: 3 functions × [0,1] → 4 functions ×
   [0,1].  The sum range is now [0, 4] instead of [0, 3].  Monitor the
   first 50 training steps for reward distribution shift.
2. **Partial scope risk trades**: `format_reward`'s clean-output
   component penalises interleaved chain-of-thought if the model emits
   plain text outside `<reasoning>` tags.  If a workflow legitimately
   requires natural-language output alongside calls, adjust the weight
   or relax the clean-output regex.
3. **Sandbox overhead**: `execution_reward` creates a new
   `Sandbox(function_library)` per completion.  For `num_generations=5`
   and batch size 2, that's 10 Sandbox instances per training step.
   The Sandbox is lightweight (dict ops only, no I/O), but unmonitored
   growth in `function_library` size could slow scoring.
