# Data Validation Pipeline

> **Last updated:** 2026-07-01
>
> Documents the validation checks applied to the four training dataset formats
> used by the ToolFormer RC-GRPO training pipeline. Every check is implemented
> in `scripts/build_datasets.py` and runs automatically when datasets are built.

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset Formats](#dataset-formats)
3. [Validation Checks](#validation-checks)
4. [Token Count Verification](#token-count-verification)
5. [Scripts Overview](#scripts-overview)
6. [Design Decisions & Rationale](#design-decisions--rationale)
7. [Edge Cases & Gotchas](#edge-cases--gotchas)
8. [Verification Results](#verification-results)
9. [Usage](#usage)
10. [Evidence](#evidence)

---

## Overview

The ToolFormer project fine-tunes Qwen3-4B on Vietnamese telecom function-calling
data across four training modes: SFT, RCTP-FT, GRPO, and RC-GRPO. Each mode
consumes a different dataset format, and each format must satisfy a set of
validation criteria before it reaches the training loop.

The validation pipeline lives in `scripts/build_datasets.py`, the script that
transforms raw gold samples and failure trajectories into the four training
files. Before this work, validators only checked **field presence** (e.g.,
"does the record have a `text` key?"). After this work, they also check
**semantic correctness**:

| Check | What it catches | Scope |
|-------|----------------|-------|
| Function-name existence | Hallucinated function names not in the function library | SFT, GRPO, RCTP |
| RCTP response structure | Missing `<reasoning>` or `<tool_call>` blocks | RCTP |
| SFT chat template format | Missing role markers or closing tag | SFT |
| Argument value code alignment | Codes that don't exist in the argument value catalog | All inputs (pre-build) |
| Pipeline traceability | Source ID propagation through all transformations | SFT, GRPO, RCTP |
| RC-GRPO dataset routing | Orphaned `rcgrpo_dataset_stage2.jsonl` no longer ignored | Notebook config |

---

## Dataset Formats

There are **four training dataset formats**, each used by a specific training mode:

### 1. SFT (`sft_dataset.jsonl`)

Used by `MODE="sft"` with `SFTTrainer`.

**Schema:**
```python
{
    "text": str,          # Full chat-formatted conversation (system + user + retriever + assistant)
    "_source_id": str | None,  # Source gold sample ID (added by this work)
}
```

**Format example** (condensed):
```
<|im_start|>system
{system_prompt}
<|im_end|>
<|im_start|>user
{query}
<|im_end|>
<|im_start|>retriever
{retrieved_functions + argument_values}
<|im_end|>
<|im_start|>assistant
<reasoning>
{reasoning}
</reasoning>
<tool_call>
{"function": "func_name", "arguments": {...}}
</tool_call>
<|im_end|>
```

**Key properties:**
- `add_generation_prompt=False` — the assistant response is included as part of the training text
- Always contains exactly the roles: `system`, `user`, `retriever`, `assistant`
- Assistant content always starts with `<reasoning>` and contains at least one `<tool_call>` block
- Abstention samples use `<tool_call>\nnull\n</tool_call>`
- 3 553 records in the active dataset (v1.0_k5)

### 2. GRPO / RC-GRPO (`grpo_dataset_stage2.jsonl` / `rcgrpo_dataset_stage2.jsonl`)

Used by `MODE="grpo"` and `MODE="rc_grpo"` with `GRPOTrainer` / `RCGRPOTrainer`.

**Schema:**
```python
{
    "prompt": str,         # Chat-formatted prompt (system + user + retriever, no assistant response)
    "ground_truth": str,   # JSON-serialized dict with 'calls' and 'reasoning'
    "query": str,          # Original user query
    "workflow_type": str,  # "single_call", "parallel", "multi_turn", or "abstention"
    "_source_id": str | None,  # Source gold sample ID (added by this work)
}
```

**Key properties:**
- `add_generation_prompt=True` — prompt ends with `<|im_start|>assistant\n` so the model generates the response
- `ground_truth` is a JSON string, not a dict
- 2 708 records each in the active dataset (stage2)
- Both files are currently byte-identical (the stage2 generator copies `grpo_dataset_stage2.jsonl`→`rcgrpo_dataset_stage2.jsonl`)
- The notebook uses `TRAIN_CONFIG["data"]["grpo_path"]` for GRPO and `TRAIN_CONFIG["data"]["rcgrpo_path"]` for RC-GRPO (with fallback)

### 3. RCTP (`rctp_dataset.jsonl`)

Used by `MODE="rctp_ft"` with `SFTTrainer` (Stage 1: Reward-Conditioned Trajectory Policy).

**Schema:**
```python
{
    "prompt_messages": list[dict],  # List of {role, content} message dicts
    "response_text": str,           # Model response with reasoning + tool_call blocks
    "reward": int,                  # Binary: 1 (expert) or 0 (failure)
    "_source_id": str | None,       # Source gold sample ID (added by this work)
}
```

**Key properties:**
- Expert trajectories (`reward=1`) are built from gold samples
- Failure trajectories (`reward=0`) are matched to gold samples by ID from `failures_dataset.jsonl`
- The reward token (`[Reward Goal: <token>]`) is injected **at training time** by the notebook's `_format_trajectory()`, NOT stored in the dataset file
- 6 596 records in the active dataset (3 553 expert + 3 043 failure)

### 4. Input gold format (`train_dataset_cleaned.jsonl`)

The source data from which all training files are derived.

**Schema (key fields):**
```python
{
    "id": str,                              # Unique sample identifier
    "query": str,                           # User query
    "ground_truth": dict,                   # {calls: [{function, arguments}], reasoning: str}
    "retrieved_functions": list[str],       # Retrieved function names
    "retrieved_argument_values": dict,      # {param_name: [{code, label, group, ...}]}
    "workflow_type": str,                   # "single_call", "parallel", "multi_turn", "abstention"
}
```

---

## Validation Checks

### 1. Post-Transformation Function-Existence Check

**Location:** `validate_sft()`, `validate_grpo()`, `validate_rctp()` in `build_datasets.py`

**Mechanism:** Each validator receives a `function_library: dict | None` parameter.
When provided, the validator extracts function names from the built records and
checks that every referenced function name exists as a key in the function library.

**How extraction works:**

| Format | Source | Method |
|--------|--------|--------|
| SFT | `text` field | Regex `<tool_call>\n(.*?)\n</tool_call>` → JSON parse → `function` key |
| GRPO | `ground_truth` field | `json.loads()` → `calls[].function` |
| RCTP | `response_text` field | Same regex as SFT |

**Helper:** `_extract_functions_from_text(text: str) -> list[str]`

```python
def _extract_functions_from_text(text: str) -> list[str]:
    """Extract unique function names from <tool_call> blocks in text.

    Parses each <tool_call>...</tool_call> block as JSON and extracts the
    ``function`` key. Handles ``null`` blocks (abstention/failure responses)
    gracefully by skipping them.
    """
```

**Error format:**
```
sft[{i}]: function {func!r} in text not found in function_library
grpo[{i}]: function {func!r} in ground_truth not found in function_library
rctp[{i}]: function {func!r} in response_text not found in function_library
```

**What it prevents:** Silent training on hallucinated function calls — the most
dangerous failure mode. If the data generator produces a function name that
doesn't exist in the schema, the model would learn to call non-existent APIs.

**Verified:** 31 functions in library. All 3 553 gold samples reference valid
function names.

### 2. RCTP Response-Structure Integrity Check

**Location:** `validate_rctp()` in `build_datasets.py`

**Mechanism:** Three structural checks on every Trajectory's `response_text`:

| Check | Condition | Error message |
|-------|-----------|---------------|
| Opening reasoning | `startswith("<reasoning>")` (pre-existing) | `response_text does not start with <reasoning>` |
| Closing reasoning | `"</reasoning>" in response_text` (new) | `response_text missing closing </reasoning>` |
| Tool call block | `"<tool_call>" in response_text and "</tool_call>" in response_text` (new) | `response_text missing <tool_call> block` |

**What it prevents:** Truncated or malformed trajectories that would train the
model to produce incomplete responses. This is especially important for RCTP
because these trajectories serve as the reward-conditioned policy prior for
RC-GRPO — broken trajectories propagate to the RL stage.

**Note:** The reward token check (`[Reward Goal: <token>]`) is NOT part of this
validator because the reward token is injected at training time by the notebook's
`_format_trajectory()` function, not stored in the dataset file. See
[Design Decisions](#reward-token-injection-location) for details.

### 3. SFT Chat Template Format Check

**Location:** `validate_sft()` in `build_datasets.py`

**Mechanism:** Checks that every SFT record's `text` field contains the required
role markers:

| Marker | Purpose |
|--------|---------|
| `<\|im_start\|>system\n` | System prompt present |
| `<\|im_start\|>user\n` | User query present |
| `<\|im_start\|>assistant\n` | Assistant response present |
| Ends with `<\|im_end\|>` | Template properly closed |

**What it does NOT check:**
- Does NOT check for `<|im_start|>retriever\n` — it's present in most samples
  but not required by the template
- Does NOT validate JSON structure — only surface-level marker presence
- Does NOT require strict ordering (in case future templates vary)

**Why strip-based closing check:** The template always appends a trailing `\n`
after the final `<|im_end|>`. Using `text.strip().endswith("<|im_end|>")`
handles this correctly while allowing for future template variations.

### 4. Argument Value Code ↔ Catalog Alignment Check

**Location:** Pre-build step in `main()` of `build_datasets.py`, using helper
`_check_retrieved_argument_values()`

**Mechanism:** Before building any dataset, validates every gold sample's
`retrieved_argument_values` against the `argument_values.json` catalog.

For each sample:
1. Get `sample["retrieved_argument_values"]` (dict of `{param_name: [entries]}`)
2. For each parameter name present in the catalog:
   - Extract all `code` values from the catalog entries for that parameter
   - Check that every code in the sample exists in the catalog's code set
3. Parameters **not** in the catalog are silently skipped (see
   [Dynamic Date Parameters](#dynamic-date-parameters))

```python
def _check_retrieved_argument_values(
    sample: dict,
    argument_values: dict,
    label: str,
    idx: int,
) -> list[str]:
    """Check that retrieved argument value codes exist in the catalog.
    Returns list of error messages (empty if all codes are valid).
    """
```

**Error format:**
```
gold[{idx}]: retrieved_argument_values.{param_name}[{j}].code={code!r} not in argument_values catalog
```

**Catalog coverage:** 21 parameter keys in `argument_values.json`. Date-type
parameters (`from_date`, `to_date`) are not in the catalog and are skipped.

### 5. Cross-Pipeline ID Traceability

**Location:** `build_sft_dataset()`, `build_grpo_dataset()`, `build_rctp_dataset()`
in `build_datasets.py`; `Trajectory` dataclass

**Mechanism:** Every output record carries a `_source_id` field that propagates
the original gold sample's `id` through the entire build pipeline.

| Builder | Output field | Source |
|---------|-------------|--------|
| `build_sft_dataset` | `record["_source_id"]` | `sample.get("id")` |
| `build_grpo_dataset` | `record["_source_id"]` | `sample.get("id")` |
| `build_rctp_dataset` (expert) | `Trajectory._source_id` | `sample.get("id")` |
| `build_rctp_dataset` (failure) | `Trajectory._source_id` | `matching[i].get("id")` |

**Serialization:** For RCTP, `_source_id` must be explicitly included in the
Trajectory→dict conversion at lines 856-863 (previously only 3 fields were
selected: `prompt_messages`, `response_text`, `reward`).

**Training-time behavior:**
- SFTTrainer strips it automatically via `remove_unused_columns=True`
- GRPOTrainer ignores extra fields in `Dataset.from_list()`
- The underscore prefix signals metadata, not training data

### 6. RC-GRPO Dataset Path Configuration

**Location:** `Qwen3_(4B)_GRPO_ToolCalling.md` / `.ipynb`, cell `TRAIN_CONFIG`

**Mechanism:** The notebook's `TRAIN_CONFIG["data"]` dict has a new key:

```python
"rcgrpo_path": str(DATA_DIR / "rcgrpo_dataset_stage2.jsonl"),
```

The dataset load at line 3579 uses MODE-aware branching:

```python
if MODE == "rc_grpo":
    data_path = TRAIN_CONFIG["data"].get("rcgrpo_path", TRAIN_CONFIG["data"]["grpo_path"])
else:
    data_path = TRAIN_CONFIG["data"]["grpo_path"]
dataset = Dataset.from_list(load_jsonl(data_path))
```

**Fallback:** If `rcgrpo_path` is missing from the config (backward compat),
`TRAIN_CONFIG["data"].get("rcgrpo_path", TRAIN_CONFIG["data"]["grpo_path"])`
falls back to `grpo_path` gracefully.

**What it fixes:** Previously, the `rcgrpo_dataset_stage2.jsonl` file existed on
disk but was never referenced by the notebook — both GRPO and RC-GRPO modes
loaded `grpo_dataset_stage2.jsonl`. The files are currently byte-identical
(the stage2 generator does `shutil.copy2`), so this is a correctness fix for
future versions where they may diverge.

---

## Token Count Verification

The standalone script `scripts/verify_token_counts.py` (599 lines) verifies that
every sample in every dataset fits within the model's context window limits.

### Limits

| Parameter | Value | Used by |
|-----------|-------|---------|
| `max_seq_length` | 8 192 | Full sequence (prompt + completion) |
| `max_prompt_length` | 7 680 | Prompt portion only |
| `max_completion_length` | 512 | Generation tokens |
| `vllm_max_model_length` | 8 192 | vLLM inference |

### Format detection

The script auto-detects dataset format:

| Format detected | Checked field | Limit applied |
|----------------|---------------|--------------|
| SFT | `text` | 8 192 |
| GRPO/RC-GRPO | `prompt` | 7 680 |
| RCTP | `prompt_messages` + `response_text` (concatenated) | 8 192 |
| Raw | `query` | 7 680 (informational) |

### Results (v1.0_k5)

| File | Samples | Avg tokens | Max tokens | Over limit |
|------|---------|-----------|------------|------------|
| `sft_dataset.jsonl` | 3 553 | 2 096.6 | 5 522 | 0 |
| `grpo_dataset_stage2.jsonl` | 2 708 | 1 421.7 | 4 428 | 0 |
| `rcgrpo_dataset_stage2.jsonl` | 2 708 | 1 421.7 | 4 428 | 0 |
| `rctp_dataset.jsonl` | 6 596 | 495.6 | 1 099 | 0 |
| `failures_dataset.jsonl` | 3 043 | 41.6 | 115 | 0 |
| `train_dataset_cleaned.jsonl` | 3 553 | 38.1 | 115 | 0 |
| `test_dataset_cleaned.jsonl` | 2 075 | 37.0 | 93 | 0 |
| **Total (13 files)** | **49 349** | — | — | **0** |

---

## Scripts Overview

### `scripts/build_datasets.py` (build_datasets.py)

The primary validation and construction script. Entry point for building all
four training files from gold samples + failures.

**Usage:**
```bash
python scripts/build_datasets.py \
    --input-base data/generated/v1.0_k5/train_dataset_cleaned.jsonl \
    --input-failures data/generated/v1.0_k5/failures_dataset.jsonl \
    --output-dir data/generated/v1.0_k5 \
    --function-library data/generated/v1.0_k5/function_library.json \
    --argument-values data/generated/v1.0_k5/argument_values.json
```

**Pipeline stages:**
1. Load gold samples, failures, function library, argument values
2. Validate argument value codes against catalog (Todo 6)
3. Build SFT dataset → validate with `validate_sft()` (Todas 1, 5)
4. Build GRPO dataset → validate with `validate_grpo()` (Todo 1)
5. Build RC-GRPO dataset → validate with `validate_grpo()` (Todo 1)
6. Build RCTP dataset → validate with `validate_rctp()` (Todas 1, 2)
7. Serialize all datasets to JSONL

**Validator signatures:**
```python
def validate_sft(records: list[dict], expected_count: int, function_library: dict | None = None) -> list[str]:
def validate_grpo(records: list[dict], expected_count: int, function_library: dict | None = None) -> list[str]:
def validate_rctp(records: list[Trajectory], min_count: int, function_library: dict | None = None) -> list[str]:
```

**Exit behavior:** If any validator returns errors, all errors are logged and
`sys.exit(1)` is called. No datasets are written when validation fails.

### `scripts/validate_dataset.py` (validate_dataset.py)

Pre-existing script for validating **input** gold datasets. Checks field presence,
enum values, missing required arguments, schema conformance.

**Note:** This script was *not* modified during this work except for one fix:
the `check_retrieved_functions` function now skips the empty-function check for
abstention samples (`workflow_type == "abstention"`). Previously, 399 abstention
samples (340 train + 59 test) were falsely flagged as having empty retrieved
functions, which is correct behavior for abstention workflows.

### `scripts/verify_token_counts.py` (verify_token_counts.py)

Standalone script that counts tokens across all dataset files and verifies
they fit within model limits. Rewritten to handle all 4 dataset formats with
correct per-format limits.

---

## Design Decisions & Rationale

### Function extraction via regex

`_extract_functions_from_text` uses regex rather than full XML parsing because:
- The `<tool_call>` blocks have a predictable single-line JSON format
- The notebook's own evaluation code (`extract_call`) uses the same regex approach
- Full XML parsing would be fragile with the deeply nested `<|im_start|>` markers

### Null handling in function extraction

Abstention and failure responses emit `<tool_call>\nnull\n</tool_call>`.
`json.loads("null")` returns Python `None`, not a dict. The helper explicitly
checks `content == "null"` before attempting JSON parsing, avoiding a
`TypeError: 'NoneType' object is not subscriptable`.

### Reward token injection location

The reward token (`[Reward Goal: <token>]`) is NOT stored in the RCTP dataset
file. It is injected at **training time** by the notebook's `_format_trajectory()`
function. This means:
- Validating reward token presence at pipeline time is **impossible**
- The pipeline stores `reward` as a binary integer (0/1) and computes
  `reward_token` from it dynamically in the `Trajectory.__post_init__()`

### Dynamic date parameters

Parameters like `from_date` and `to_date` contain per-sample date values
(e.g., `"2024-05-31"`, `"2026-07-01"`) that are dynamically generated and
cannot be exhaustively cataloged. The argument value validator skips parameters
that don't exist in `argument_values.json`, preventing false positives on
date-type parameters (4 414 would otherwise be flagged in the v1.0_k5 dataset).

### RC-GRPO path branching placement

The dataset load at notebook line 3579 is **outside** the MODE check —
shared by both GRPO and RC-GRPO modes. The branching must guard the path
selection BEFORE the shared `Dataset.from_list(load_jsonl(data_path))` call,
not inside an `if MODE == "rc_grpo":` block that wraps only the trainer
construction.

### RCTP serialization trap

The Trajectory→dict conversion at lines 856-863 of `build_datasets.py`
explicitly selects only 3 fields:
```python
rctp_records = [
    {
        "prompt_messages": t.prompt_messages,
        "response_text": t.response_text,
        "reward": t.reward,
        "_source_id": t._source_id,  # Added — was silently dropped
    }
    for t in rctp_trajectories
]
```

Any new field added to the `Trajectory` dataclass will be **silently dropped**
from the serialized output unless explicitly listed here.

### Backward compatibility

- `function_library` and `argument_values` are optional parameters on all
  validators (default `None`). Existing call sites that don't pass them
  continue to work.
- `_source_id` is optional (`str | None = None`) at both the Trajectory
  dataclass and output record levels.
- `rcgrpo_path` uses `dict.get(key, fallback)` for configs that lack the key.

---

## Edge Cases & Gotchas

### SFT text trailing newline

The `apply_chat_template` function always appends `\n` after each message,
including the final `<|im_end|>`. The closing check uses
`text.strip().endswith("<|im_end|>")` rather than `text.endswith("<|im_end|>")`.

### Abstention samples

Samples with `workflow_type="abstention"` produce:
- No tool calls: `<tool_call>\nnull\n</tool_call>` instead of a JSON function call
- Only expert trajectories (no failure trajectories matched)
- Empty `retrieved_argument_values` in some cases

The validators handle abstention correctly:
- `_extract_functions_from_text` skips `null` blocks
- `validate_rctp` does NOT require `<tool_call>` blocks for all samples
  (null blocks count as tool_call blocks — they have the XML tags)
- `_check_retrieved_argument_values` returns empty errors for empty input

### Trajectory reward distribution

RCTP validation emits a WARNING (not an error) when all trajectories have the
same reward value:
```
rctp: records contain only reward=0 (no failure samples matched to gold by id)
```

This happens when failure IDs don't match any gold sample IDs (configuration
issue), not a data corruption issue.

### GRPO ground_truth edge cases

- `ground_truth` can be an empty string `""` — the JSON decoder catches this
  via `json.JSONDecodeError`
- `calls` can be an empty list `[]` — the validator silently handles this
- `calls` can be missing the `function` key — the generator creates a
  `json.JSONDecodeError`-like scenario, handled by the try/except

### vLLM stop token

The notebook configures vLLM with:
```python
SamplingParams(stop=["</tool_call>"], include_stop_str_in_output=True)
```

This ensures the model generates valid `<tool_call>` blocks. The validators
assume this same format (newline inside tags, JSON on single line).

---

## Verification Results

### E2E Pipeline Run

```text
python scripts/build_datasets.py \
    --input-base data/generated/v1.0_k5/train_dataset_cleaned.jsonl \
    --input-failures data/generated/v1.0_k5/failures_dataset.jsonl \
    --output-dir /tmp/verify \
    --function-library data/generated/v1.0_k5/function_library.json \
    --argument-values data/generated/v1.0_k5/argument_values.json
```

| Dataset | Records | Status |
|---------|---------|--------|
| `sft_dataset.jsonl` | 3 553 | ✅ Zero errors |
| `grpo_dataset.jsonl` | 3 553 | ✅ Zero errors |
| `rcgrpo_dataset.jsonl` | 3 553 | ✅ Zero errors |
| `rctp_dataset.jsonl` | 6 596 | ✅ Zero errors |

### Negative Tests (Adversarial)

| Test | Input | Expected | Result |
|------|-------|----------|--------|
| Fake function in SFT text | `{"function": "FAKE_FUNC"}` | Rejected | ✅ `sft[0]: function 'FAKE_FUNC' not found in function_library` |
| Fake function in GRPO GT | `{"calls": [{"function": "FAKE_FUNC2"}]}` | Rejected | ✅ `grpo[0]: function 'FAKE_FUNC2' not found in function_library` |
| Missing `</reasoning>` in RCTP | Truncated response | Rejected | ✅ `response_text missing closing </reasoning>` |
| Missing `<tool_call>` in RCTP | Response without calls | Rejected | ✅ `response_text missing <tool_call> block` |
| Missing `<\|im_start\|>assistant` in SFT | Incomplete template | Rejected | ✅ `text missing <|im_start|>assistant marker` |
| Missing closing `<\|im_end\|>` in SFT | Truncated template | Rejected | ✅ `text does not end with <|im_end|>` |
| Invalid arg value code | `code: "INVALID_SEV"` | Rejected | ✅ `code='INVALID_SEV' not in argument_values catalog` |
| Dynamic date param | `code: "2024-05-31"` not in catalog | Skipped | ✅ No error (parameter not in catalog) |

### Token Count Verification

```text
Total: 42 243 samples across 13 files
All samples fit within token limits ✅
```

---

## Usage

### Building all 4 training files

```bash
python scripts/build_datasets.py \
    --input-base data/generated/v1.0_k5/train_dataset_cleaned.jsonl \
    --input-failures data/generated/v1.0_k5/failures_dataset.jsonl \
    --output-dir data/generated/v1.0_k5 \
    --function-library data/generated/v1.0_k5/function_library.json \
    --argument-values data/generated/v1.0_k5/argument_values.json
```

### Verifying token counts

```bash
# All files in data/generated/v1.0_k5/
python scripts/verify_token_counts.py
```

### Cross-checking input datasets

```bash
python scripts/validate_dataset.py --data-dir data/generated/v1.0_k5
```

### Quick import test

```bash
python3 -c "from scripts.build_datasets import validate_sft, validate_grpo, validate_rctp; print('import OK')"
```

### Generating stage2 datasets (GRPO/RC-GRPO)

```bash
python scripts/generate_stage2_dataset.py
```

**Note:** Stage2 generation produces `rcgrpo_dataset_stage2.jsonl` as a copy of
`grpo_dataset_stage2.jsonl`. When the two datasets diverge in the future, the
notebook's MODE-aware branching will load the correct file for each mode.

---

## Evidence

Implementation evidence is stored under `.omo/evidence/`:

| File | Contains |
|------|----------|
| `task-1-fix-data-validation-gaps.txt` | Function-existence check — E2E run output + negative tests |
| `task-2-fix-data-validation-gaps.txt` | RCTP response-structure check — E2E + negative tests |
| `task-3-fix-data-validation-gaps.txt` | RC-GRPO path — grep output + fallback verification |
| `task-4-fix-data-validation-gaps.txt` | _source_id traceability — field presence in all 4 files |
| `task-5-fix-data-validation-gaps.txt` | SFT format check — E2E + negative tests |
| `task-6-fix-data-validation-gaps.txt` | Arg value alignment — catalog check + date param handling |
| `verify_token_counts.json` | Token count verification for all 13 files |

---

## Files Modified

| File | Type of change |
|------|----------------|
| `scripts/build_datasets.py` | +`import re`, +`_extract_functions_from_text()`, +`_check_retrieved_argument_values()`, updated `validate_sft/grpo/rctp` signatures + bodies, updated `build_sft/grpo/rctp_dataset()` with `_source_id`, updated `Trajectory` dataclass, updated `main()` callsites + pre-build arg value check |
| `Qwen3_(4B)_GRPO_ToolCalling.md` | +`"rcgrpo_path"` in `TRAIN_CONFIG["data"]`, +MODE-aware branching at dataset load line |
| `Qwen3_(4B)_GRPO_ToolCalling.ipynb` | Synced from `.md` via `jupytext --sync` |
| `scripts/validate_dataset.py` | Fixed `check_retrieved_functions` to skip empty-function check for abstention workflow |
| `scripts/verify_token_counts.py` | Rewritten with correct model limits (8 192 max_seq, 7 680 max_prompt), 4-format auto-detection |
