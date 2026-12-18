"""Telecom function-calling Gymnasium environment for NeMo Gym integration.

Provides:
- TelecomFunctionCallingEnv: Gymnasium env for tool-calling evaluation
- reward_fn: Exact-match and partial-match scoring
- evaluate: Dataset-level evaluation harness

Usage:
    from toolformer.nemo_gym_env import TelecomFunctionCallingEnv, evaluate
    env = TelecomFunctionCallingEnv(dataset_path="data/train_dataset.jsonl")
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""

from toolformer.nemo_gym_env.core import TelecomFunctionCallingEnv
from toolformer.nemo_gym_env.eval import evaluate
from toolformer.nemo_gym_env.rewards import (
    combined_reward,
    exact_match_score,
    partial_function_score,
)

__all__ = [
    "TelecomFunctionCallingEnv",
    "exact_match_score",
    "partial_function_score",
    "combined_reward",
    "evaluate",
]
