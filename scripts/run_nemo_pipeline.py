#!/usr/bin/env python3
"""
run_nemo_pipeline.py — Generate telecom function-calling dataset using NeMo Data Designer.

Replaces prepare_data.py + data_generator.py + generate_failures.py.

Usage:
    python scripts/run_nemo_pipeline.py \\
        --func-lib data/generated/v2.0/function_library.json \\
        --arg-vals data/generated/v2.0/argument_values.json \\
        --output data/generated/v2.0/train_dataset.jsonl \\
        --samples-per-func 5 \\
        --workflow-ratio 0.65 0.25 0.10 \\
        --model gpt-4o-mini

    python scripts/run_nemo_pipeline.py --dry-run

Dependencies: data-designer>=0.8.0, pandas, pyarrow
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import uuid
from pathlib import Path
from typing import Any

from toolformer import DATA_DIR

logger = logging.getLogger(__name__)

# ── NeMo Data Designer imports ──────────────────────────────────────────

try:
    from data_designer.config.column_configs import LLMStructuredColumnConfig
    from data_designer.config.config_builder import DataDesignerConfigBuilder
    from data_designer.config.models import (
        ChatCompletionInferenceParams,
        ModelConfig,
        ModelProvider,
    )
    from data_designer.config.seed_source_dataframe import DataFrameSeedSource
    from data_designer.interface.data_designer import DataDesigner
except ImportError as e:
    raise ImportError(
        "NeMo Data Designer not found. Install: pip install 'data-designer>=0.8.0'"
    ) from e

try:
    import pandas as pd
except ImportError:
    raise ImportError("pandas required. Install: pip install pandas pyarrow")


# ── Constants ───────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_DIR = ROOT / DATA_DIR
PROMPT_DIR = ROOT / "config" / "nemo" / "prompts"
DEFAULT_WORKFLOW_RATIOS = (0.65, 0.25, 0.10)


# ── I/O ─────────────────────────────────────────────────────────────────


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_prompt(name: str) -> str:
    path = PROMPT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


# ── Seed row builder ────────────────────────────────────────────────────


def build_seed_df(
    func_lib: dict[str, dict],
    arg_vals: dict[str, Any],
    samples_per_func: int,
    ratios: tuple[float, float, float],
    seed: int = 42,
) -> pd.DataFrame:
    """Build a seed DataFrame with one row per sample to generate.

    Each row contains the input columns referenced by the Jinja2 prompt
    templates (fn_schema, fn_schemas, fn_name, workflow_type, etc.).
    """
    rng = random.Random(seed)
    fn_names = list(func_lib.keys())
    single_r, parallel_r, abstention_r = ratios
    rows: list[dict[str, Any]] = []

    # Single-call: one function per row
    for fn_name in fn_names:
        schema = func_lib[fn_name]
        for _ in range(samples_per_func):
            rows.append(
                {
                    "fn_name": fn_name,
                    "fn_schema": json.dumps(schema, ensure_ascii=False),
                    "fn_schemas": "",
                    "workflow_type": "single_call",
                    "catalog_context": json.dumps(
                        _truncate_catalog(arg_vals, 5, rng), ensure_ascii=False
                    )
                    if arg_vals
                    else "",
                }
            )

    # Parallel: 2-3 functions per row (ratio-adjusted count)
    n_parallel = int(len(fn_names) * samples_per_func * parallel_r / single_r)
    for _ in range(max(n_parallel, 5)):
        k = rng.randint(2, 3)
        subset = rng.sample(fn_names, k)
        schemas_str = "\n\n---\n\n".join(
            json.dumps(func_lib[n], ensure_ascii=False) for n in subset
        )
        rows.append(
            {
                "fn_name": "",
                "fn_schema": "",
                "fn_schemas": schemas_str,
                "workflow_type": "parallel",
                "catalog_context": "",
            }
        )

    # Abstention: 3-5 functions where query is incomplete
    n_abstention = int(len(fn_names) * samples_per_func * abstention_r / single_r)
    for _ in range(max(n_abstention, 3)):
        k = rng.randint(3, 5)
        subset = rng.sample(fn_names, k)
        schemas_str = "\n\n---\n\n".join(
            json.dumps(func_lib[n], ensure_ascii=False) for n in subset
        )
        rows.append(
            {
                "fn_name": "",
                "fn_schema": "",
                "fn_schemas": schemas_str,
                "workflow_type": "abstention",
                "catalog_context": "",
            }
        )

    return pd.DataFrame(rows)


def _truncate_catalog(arg_vals: dict, max_per_param: int, rng: random.Random) -> dict:
    """Keep only *max_per_param* values per parameter to avoid oversized prompts."""
    truncated: dict[str, list] = {}
    for param, values in arg_vals.items():
        if isinstance(values, list) and len(values) > max_per_param:
            truncated[param] = rng.sample(values, max_per_param)
        else:
            truncated[param] = values
    return truncated


# ── Config builder ──────────────────────────────────────────────────────


BUILTIN_PROMPT = """\
{% if workflow_type == "single_call" %}
You are a telecom network operations expert creating training data for a function-calling model.

Given the following telecom network function schema:

{{ fn_schema }}

Generate 1 realistic Vietnamese query that a network operations engineer would ask,
along with the exact function call (with realistic argument values) that answers it.

Include a detailed reasoning trace explaining the step-by-step thought process:
- Why this function is the right choice for the query
- How each argument value was determined from the query context
- Any relevant telecom domain knowledge used

Respond with a JSON object with this structure:
{"query": "<question in Vietnamese>", "reasoning": "<detailed step-by-step reasoning in English or Vietnamese>", "workflow_type": "single_call", "ground_truth": {"calls": [{"function": "<name>", "arguments": {...}}], "reasoning": "<same reasoning>"}}

Rules:
- function_name must match the provided function
- All required params present; use realistic telecom values
- Only use params from the schema
- Vietnamese query only
- Return only the JSON object
{% elif workflow_type == "parallel" %}
You are a telecom network operations expert creating training data for a function-calling model.

Given these telecom network function schemas:

{{ fn_schemas }}

Generate 1 Vietnamese query that requires calling MULTIPLE of these functions simultaneously.

Include a detailed reasoning trace explaining the step-by-step thought process:
- Why multiple functions are needed vs a single call
- How the calls relate to each other (sequential dependency vs parallel independent)
- How each argument value was determined

Respond with a JSON object with this structure:
{"query": "<question in Vietnamese>", "reasoning": "<detailed step-by-step reasoning>", "workflow_type": "parallel", "ground_truth": {"calls": [{"function": "<name>", "arguments": {...}}, {"function": "<name>", "arguments": {...}}], "reasoning": "<same reasoning>"}}

Rules:
- Each call must use one of the provided functions with all required params
- Vietnamese query only
- Return only JSON
{% elif workflow_type == "abstention" %}
You are a telecom network operations expert creating training data for a function-calling model.

Given these telecom network function schemas:

{{ fn_schemas }}

Generate 1 Vietnamese query where the model should NOT call any function because
the required info is missing, the query is out of scope, or needs clarification.

Include a detailed reasoning trace explaining why none of the available functions
can answer the query — what information is missing or why the query is out of scope.

Respond with a JSON object with this structure:
{"query": "<ambiguous query in Vietnamese>", "reasoning": "<detailed reasoning explaining why abstention is correct>", "workflow_type": "abstention", "ground_truth": {"calls": [], "refusal_message": "<helpful message>", "reasoning": "<same reasoning>"}}

Rules:
- Query must be ambiguous or incomplete such that no function can answer it
- calls must be an empty array
- Vietnamese only
{% endif %}
"""


def build_config(
    model_name: str,
    provider: str,
    prompt_template: str | None = None,
    output_schema: dict | None = None,
) -> DataDesignerConfigBuilder:
    """Build a DataDesignerConfigBuilder with one model and one LLM column.

    The output schema includes ``reasoning`` as a top-level field alongside
    ``query``, ``workflow_type``, and ``ground_truth``. Downstream consumers
    (``build_datasets.py``) read it from ``ground_truth`` for backward compat.
    """
    if output_schema is None:
        output_schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "reasoning": {"type": "string"},
                "workflow_type": {"type": "string"},
                "ground_truth": {"type": "object"},
            },
            "required": ["query", "workflow_type"],
        }

    builder = DataDesignerConfigBuilder()

    builder.add_model_config(
        ModelConfig(
            alias="generator",
            model=model_name,
            provider=provider,
            inference_parameters=ChatCompletionInferenceParams(
                temperature=0.7,
                max_tokens=4096,
                max_parallel_requests=8,
            ),
        )
    )

    prompt_text = prompt_template or BUILTIN_PROMPT
    builder.add_column(
        LLMStructuredColumnConfig(
            name="generated",
            prompt=prompt_text,
            model_alias="generator",
            output_format=output_schema,
        )
    )

    return builder


# ── Output formatting ──────────────────────────────────────────────────


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "query": {"type": "string"},
        "reasoning": {"type": "string"},
        "workflow_type": {
            "type": "string",
            "enum": ["single_call", "parallel", "abstention"],
        },
        "ground_truth": {"type": "object"},
        "retrieved_functions": {"type": "array", "items": {"type": "string"}},
        "retrieved_argument_values": {"type": "object"},
        "split": {"type": "string"},
    },
    "required": ["id", "query", "reasoning", "workflow_type", "ground_truth"],
}


def build_model_providers(provider: str) -> list[ModelProvider] | None:
    """Build optional custom model providers for Data Designer.

    Returns ``None`` to use Data Designer's default providers (openai,
    openrouter, cerebras, groq), or a list with a custom provider for
    providers not in the defaults (e.g. ``nvidia``).
    """
    if provider == "nvidia":
        return [
            ModelProvider(
                name="nvidia",
                endpoint="https://integrate.api.nvidia.com/v1",
                api_key=os.environ.get("NVIDIA_API_KEY", ""),
                provider_type="openai",
                extra_body={"chat_template_kwargs": {"thinking_mode": "enabled"}},
            ),
        ]
    if provider == "opencode":
        return [
            ModelProvider(
                name="opencode",
                endpoint="https://opencode.ai/zen/v1",
                api_key=os.environ.get("OPENCODE_API_KEY", ""),
                provider_type="openai",
            ),
        ]
    if provider == "groq":
        return [
            ModelProvider(
                name="groq",
                endpoint="https://api.groq.com/openai/v1",
                api_key=os.environ.get("GROQ_API_KEY", ""),
                provider_type="openai",
            ),
        ]
    return None


def format_results(
    raw_df: pd.DataFrame,
    func_lib: dict,
    split: str = "train",
) -> list[dict]:
    """Convert Data Designer output DataFrame to build_datasets.py-compatible JSONL.

    The ``generated`` column should contain a dict with query, reasoning,
    workflow_type, and ground_truth. ``reasoning`` is extracted as a top-level
    attribute for easier downstream consumption.
    """
    fn_names = list(func_lib.keys())
    rng = random.Random(42)
    samples: list[dict] = []

    for _, row in raw_df.iterrows():
        generated = row.get("generated")
        if not generated or not isinstance(generated, dict):
            logger.warning("Skipping row with missing generated column")
            continue

        wt = generated.get("workflow_type") or row.get("workflow_type", "single_call")
        gt = generated.get("ground_truth", {})

        # Extract reasoning from ground_truth to top-level attribute
        reasoning = generated.get("reasoning") or gt.get("reasoning", "")

        sample = {
            "id": str(uuid.uuid4()),
            "query": generated.get("query", ""),
            "reasoning": reasoning,
            "workflow_type": wt,
            "ground_truth": gt,
            "retrieved_functions": rng.sample(fn_names, min(10, len(fn_names))),
            "retrieved_argument_values": {},
            "split": split,
        }
        samples.append(sample)

    return samples


# ── Main pipeline ───────────────────────────────────────────────────────


def run_pipeline(
    func_lib_path: Path,
    arg_vals_path: Path,
    output_path: Path,
    samples_per_func: int = 5,
    workflow_ratios: tuple[float, float, float] = DEFAULT_WORKFLOW_RATIOS,
    model: str = "gpt-4o-mini",
    provider: str = "openai",
    dry_run: bool = False,
    seed: int = 42,
) -> None:
    logger.info("Loading function library from %s", func_lib_path)
    func_lib = _load_json(func_lib_path)

    arg_vals = {}
    if arg_vals_path.exists():
        arg_vals = _load_json(arg_vals_path)
    logger.info(
        "Functions: %d | Argument-value catalog: %d keys", len(func_lib), len(arg_vals)
    )

    # Build seed data
    seed_df = build_seed_df(func_lib, arg_vals, samples_per_func, workflow_ratios, seed)
    logger.info("Seed rows: %d", len(seed_df))
    for wt in ["single_call", "parallel", "abstention"]:
        count = (seed_df["workflow_type"] == wt).sum()
        logger.info("  %s: %d rows", wt, count)

    if dry_run:
        logger.info("Dry run — generation skipped. Execute with --output to run.")
        return

    # Build config — uses default output schema (query, reasoning, workflow_type, ground_truth)
    builder = build_config(model, provider)
    builder.with_seed_dataset(DataFrameSeedSource(df=seed_df))

    # Execute
    model_providers = build_model_providers(provider)
    dd = DataDesigner(model_providers=model_providers)
    if model_providers:
        logger.info(
            "  custom provider: %s -> %s",
            model_providers[0].name,
            model_providers[0].endpoint,
        )
    logger.info("DataDesigner create: %d records...", len(seed_df))
    results = dd.create(builder, num_records=len(seed_df))
    logger.info("Generation done. Type: %s", type(results))

    # Collect output
    generated_df = results.dataset if hasattr(results, "dataset") else results
    logger.info(
        "Output shape: %s",
        generated_df.shape if hasattr(generated_df, "shape") else "?",
    )

    # Format
    samples = format_results(generated_df, func_lib)
    logger.info("Valid samples: %d", len(samples))

    # Write
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    logger.info("Written: %s (%d samples)", output_path, len(samples))


# ── CLI ─────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate telecom function-calling dataset with NeMo Data Designer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--func-lib", type=Path, default=SCHEMA_DIR / "function_library.json"
    )
    p.add_argument("--arg-vals", type=Path, default=SCHEMA_DIR / "argument_values.json")
    p.add_argument("--output", type=Path, default=SCHEMA_DIR / "train_dataset.jsonl")
    p.add_argument("--samples-per-func", type=int, default=5)
    p.add_argument(
        "--workflow-ratio",
        type=float,
        nargs=3,
        default=DEFAULT_WORKFLOW_RATIOS,
        metavar=("SINGLE", "PARALLEL", "ABSTENTION"),
    )
    p.add_argument(
        "--provider",
        default="openai",
        choices=["openai", "openrouter", "cerebras", "groq", "nvidia", "opencode"],
    )
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_pipeline(
        func_lib_path=args.func_lib,
        arg_vals_path=args.arg_vals,
        output_path=args.output,
        samples_per_func=args.samples_per_func,
        workflow_ratios=args.workflow_ratio,
        model=args.model,
        provider=args.provider,
        dry_run=args.dry_run,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
