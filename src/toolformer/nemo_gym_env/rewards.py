"""Reward functions for telecom function-calling evaluation."""

from __future__ import annotations

from typing import Any


def exact_match_score(
    predicted_calls: list[dict[str, Any]],
    target_calls: list[dict[str, Any]],
) -> float:
    """Exact match: all calls must match name + arguments exactly.

    Returns 1.0 for exact match, 0.0 otherwise.
    """
    if len(predicted_calls) != len(target_calls):
        return 0.0

    # Match by position (order matters)
    for pred, target in zip(predicted_calls, target_calls):
        if pred.get("function") != target.get("function"):
            return 0.0
        pred_args = pred.get("arguments", {})
        target_args = target.get("arguments", {})
        if pred_args != target_args:
            return 0.0

    return 1.0


def partial_function_score(
    predicted_calls: list[dict[str, Any]],
    target_calls: list[dict[str, Any]],
) -> float:
    """Partial match: credit for correct function names and individual args.

    Each prediction consumes at most one target. Missing and extra calls score zero.
    - 0.6 weight for function name correctness (macro average over calls)
    - 0.4 weight for argument value correctness (macro average over calls)
    """
    if not target_calls:
        # Abstention: correct answer is empty calls
        return 1.0 if not predicted_calls else 0.0

    if not predicted_calls:
        return 0.0

    remaining = list(target_calls)
    score = 0.0
    for prediction in predicted_calls:
        args = prediction.get("arguments", {})
        best = 0.0
        for index, target in enumerate(remaining):
            if not prediction.get("function") or prediction["function"] != target.get(
                "function"
            ):
                continue
            expected = target.get("arguments", {})
            keys = args.keys() | expected.keys()
            matches = sum(
                args[key] == expected[key] for key in args.keys() & expected.keys()
            )
            credit = 0.6 + 0.4 * (matches / len(keys) if keys else 1.0)
            if credit > best:
                best = credit
                best_index = index
        if best:
            remaining.pop(best_index)
            score += best
    return score / max(len(predicted_calls), len(target_calls))


def combined_reward(
    predicted_calls: list[dict[str, Any]],
    target_calls: list[dict[str, Any]],
    exact_weight: float = 0.5,
) -> float:
    """Blend exact match (binary) and partial match (continuous).

    Useful for RL training where exact match provides a sparse signal
    and partial match provides dense shaping.
    """
    exact = exact_match_score(predicted_calls, target_calls)
    partial = partial_function_score(predicted_calls, target_calls)
    return exact_weight * exact + (1 - exact_weight) * partial
