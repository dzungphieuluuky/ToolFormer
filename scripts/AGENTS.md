# scripts/ — Data Pipeline

There are **two generation pipelines**: the original (pure Python + LLM API) and the **NeMo pipeline** (NVIDIA Data Designer + Gymnasium). Both produce the same output format consumed by `build_datasets.py`.

---

## Pipeline: NeMo (preferred)

```bash
uv run --extra nemo python scripts/run_nemo_pipeline.py --output outputs/nemo/train_dataset.jsonl
```

### NeMo Pipeline Order

1. **Build seed rows** → `run_nemo_pipeline.py` loads `function_library.json` and `argument_values.json`, samples functions per workflow type (single_call 65%, parallel 25%, abstention 10%), and builds a DataFrame with `fn_name`, `fn_schema`, `workflow_type`.
2. **Generate** → `DataDesigner.create()` runs LLM-structured columns via the configured model (default: gpt-4o-mini). Each row's Jinja2 prompt references seed columns and produces `{query, workflow_type, ground_truth}`.
3. **Distill** → Optional: compress ground_truth to minimal function text via distillation column.
4. **Score** → Judge column scores each sample (1-5) using the rubric template.
5. **Validate** → Optional: stream output through existing `validate_dataset.py`.
6. **Build training datasets** → `build_datasets.py` (unchanged) consumes the JSONL.

### NeMo Gym Environment

Located at `src/toolformer/nemo_gym_env/`. A Gymnasium-compatible environment for evaluating/RL-training function-calling agents:

| File | Purpose |
|------|---------|
| `core.py` | `TelecomFunctionCallingEnv` — step/act/observe loop |
| `rewards.py` | `exact_match_score`, `partial_function_score`, `combined_reward` |
| `eval.py` | `evaluate()` — batch eval with LLM-as-judge |
| `__init__.py` | Public API exports |

Reward signals:
- **Exact match** (0/1): all function names + arguments match ground truth
- **Partial function score** (0.0-1.0): weighted by function name correctness (60%) + argument match (40%)
- **Combined reward** (0.0-1.0): weighted average of exact + partial

---

## Pipeline: Original (legacy)

Use only for reference or regression comparison.

### Original Pipeline Order

1. **Schema** → `prepare_data.py` parses Excel or loads function schema, splits train/test, builds retrieval index, generates synthetic data, enriches with argument values.
2. **Generate gold** → `data_generator.py` prompts an LLM API for synthetic (query, ground_truth) pairs. Configurable workflow distribution (single_call 65%, parallel 25%, abstention 10%).
3. **Validate** → `validate_dataset.py` runs quality checks (enum violations, missing args, schema conformance). Produces `*_cleaned.jsonl` (~11% dropped).
4. **Clean** → `clean_dataset.py` batch-fixes or filters common dataset issues.
5. **Generate failures** → `generate_failures.py` creates failure trajectories (three-tier: LLM / heuristic / legacy). Produces `failures_dataset.jsonl`.
6. **Build training datasets** → `build_datasets.py` (unchanged, shared by both pipelines).
7. **Retrieve** → `src/toolformer/retrieval.py` provides `FunctionRetriever` (BM25/hybrid, Vietnamese-aware) and `ArgumentValueRetriever`.
8. **Enrich** → `src/toolformer/value_catalog.py` builds argument value catalogs; `src/toolformer/vietnamese_normalizer.py` provides Vietnamese text normalization for retrieval.

### Running (original)

```bash
uv run --extra generation python scripts/prepare_data.py --config path/to/config.yaml
uv run python scripts/validate_dataset.py
uv run python scripts/inspect_dataset.py
```

## Utilities (shared)

| File | Lines | Purpose |
|------|-------|---------|
| `excel_parser.py` | 115 | Parse Excel function sheets into schema JSON |
| `inspect_dataset.py` | 274 | CLI inspection and stats for JSONL datasets |
| `nb_to_md.py` | 233 | Convert Jupyter notebook to research-writeup Markdown |
| `prepare_data.py` | — | **Legacy** — replaced by `run_nemo_pipeline.py` |
| `src/toolformer/vietnamese_normalizer.py` | 106 | Vietnamese text normalization for retrieval |
| `rerank_functions.py` | 148 | Cross-encoder reranking of retrieved functions |
| `verify_token_counts.py` | 599 | Verify dataset token counts against model limits (all formats) |
| `build_datasets.py` | — | **Shared** — consumes output from either pipeline |
| `src/toolformer/retrieval.py` | 603 | **Shared** — FunctionRetriever + ArgumentValueRetriever |
| `validate_dataset.py` | — | **Shared** — quality checks for either pipeline |

## Where to Look

| Task | File | Pipeline |
|------|------|----------|
| Generate synthetic samples (new) | `run_nemo_pipeline.py` | NeMo |
| Generate synthetic samples (old) | `data_generator.py` | Original |
| Generate failures (new) | `run_nemo_pipeline.py` | NeMo |
| Generate failures (old) | `generate_failures.py` | Original |
| Validate/clean dataset | `validate_dataset.py`, `clean_dataset.py` | Either |
| Build retrieval index | `src/toolformer/retrieval.py` | Either |
| Rerank retrieved functions | `rerank_functions.py` | Either |
| Verify token counts | `verify_token_counts.py` | Either |
| Build training datasets | `build_datasets.py` | Either |
| Parse functions from Excel | `excel_parser.py` | Original |
| Inspect dataset stats | `inspect_dataset.py` | Either |
| Prepare data (NeMo) | `run_nemo_pipeline.py` | NeMo |
| Prepare data (original) | `prepare_data.py` | Original |
| Gymnasium env | `src/toolformer/nemo_gym_env/` | NeMo |

## Conventions

- Run commands from the project root with uv. Import shared code from `toolformer`.
- The original pipeline reads a user-supplied OmegaConf YAML file.
- Use Python logging and run `uv run python -m unittest discover -s tests` after changes.
- Dataset defaults come from `toolformer.DATA_DIR`. Keep outputs for separate experiments in separate directories.
