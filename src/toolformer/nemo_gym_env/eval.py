"""Dataset-level evaluation harness for telecom function-calling.

Usage:
    python -m toolformer.nemo_gym_env.eval \\
        --dataset data/generated/v2.0/train_dataset_cleaned.jsonl \\
        --func-lib data/generated/v2.0/function_library.json \\
        --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]

from toolformer import DATA_DIR
from toolformer.nemo_gym_env.core import TelecomFunctionCallingEnv
from toolformer.nemo_gym_env.rewards import partial_function_score

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a telecom network operations assistant. You have access to telecom network
function APIs. Given a user query, call the appropriate function(s) with the
correct arguments.

Respond only with JSON. For multiple calls, return an array of call objects.
For one call, use this format:
{
  "function": "<function_name>",
  "arguments": {
    "<param1>": "<value1>",
    "<param2>": "<value2>"
  }
}

Rules:
- Choose the function that best matches the query
- Provide ALL required arguments with realistic values
- Use the exact function name as shown in the schema
- If no function fits, respond with {"function": "", "arguments": {}}
"""


def _make_openai_fn_call(
    client: Any,
    query: str,
    function_schemas: str,
    model: str = "gpt-4o-mini",
) -> object:
    """Call OpenAI-style API and extract function call."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Function schemas:\n{function_schemas}\n\nQuery: {query}",
        },
    ]

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=1024,
    )
    content = resp.choices[0].message.content or ""

    # Parse JSON response
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("```", 1)[0]
    content = content.strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def evaluate(
    dataset_path: str | Path,
    function_library_path: str | Path,
    model: str = "gpt-4o-mini",
    max_samples: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run evaluation on a dataset using an OpenAI-compatible model.

    Returns aggregated metrics.
    """
    env = TelecomFunctionCallingEnv(
        dataset_path=dataset_path,
        function_library_path=function_library_path,
        max_steps=1,
        seed=seed,
    )

    if OpenAI is None:
        raise ImportError("openai package required. Install: pip install 'openai<3.0'")

    client = OpenAI()
    exact_total = partial_total = 0.0
    total_samples = max(0, min(max_samples, len(env.dataset)))

    logger.info("Evaluating %d samples with model=%s", total_samples, model)

    for i in range(total_samples):
        obs, _ = env.reset(options={"index": i})
        action = _make_openai_fn_call(
            client, obs["query"], obs["function_schemas"], model
        )
        _, exact, _, _, step_info = env.step(action)
        calls = step_info["predicted_calls"]
        partial = (
            0.0
            if calls is None
            else partial_function_score(calls, step_info["target_calls"])
        )
        exact_total += exact
        partial_total += partial

        if (i + 1) % 10 == 0:
            logger.info(
                "  Progress: %d/%d (exact_acc=%.1f%%)",
                i + 1,
                total_samples,
                100 * exact_total / (i + 1),
            )

    count = total_samples or 1
    metrics = {
        "model": model,
        "samples": total_samples,
        "exact_accuracy": exact_total / count,
        "mean_partial_score": partial_total / count,
        "mean_combined_score": (exact_total + partial_total) / (2 * count),
    }

    logger.info("Results: %s", json.dumps(metrics, indent=2))
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate telecom function-calling accuracy"
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=Path(DATA_DIR) / "test_dataset_cleaned.jsonl",
    )
    p.add_argument(
        "--func-lib",
        type=Path,
        default=Path(DATA_DIR) / "function_library.json",
    )
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--max-samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    evaluate(
        dataset_path=args.dataset,
        function_library_path=args.func_lib,
        model=args.model,
        max_samples=args.max_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
