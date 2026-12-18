"""Telecom function-calling Gymnasium environment.

The environment simulates a telecom network operations task where an agent
must call the correct function(s) with correct arguments based on a
natural-language query.

Observation: dict with "query" (str), "functions" (list of schema dicts)
Action: dict with "function" (str) and "arguments" (dict)
Reward: based on function/argument match to ground truth
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import SupportsFloat

import gymnasium as gym
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Dict, Discrete, Text

from toolformer.nemo_gym_env.rewards import exact_match_score


def parse_action(action: object) -> list[dict] | None:
    """Keep invalid responses distinct from an explicit abstention."""
    if action == {"function": "", "arguments": {}}:
        return []
    calls = action if isinstance(action, list) else [action]
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), str):
            return None
        if not call["function"].strip() or not isinstance(call.get("arguments"), dict):
            return None
    return calls


class TelecomFunctionCallingEnv(gym.Env):
    """Gymnasium environment for evaluating telecom function-calling accuracy.

    The environment samples queries from a dataset; the agent must produce
    the correct function call(s) with correct arguments.

    Args:
        dataset_path: Path to JSONL dataset with query + ground_truth.
        function_library_path: Path to function_library.json.
        max_steps: Max steps per episode (default: 3).
        seed: Random seed for dataset shuffling.
        reward_fn: Callable(predicted_calls, target_calls) -> float.
            Default: exact_match_score.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        dataset_path: str | Path,
        function_library_path: str | Path | None = None,
        max_steps: int = 3,
        seed: int = 42,
        reward_fn=None,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.dataset = self._load_dataset(dataset_path)
        self.rng = random.Random(seed)
        self.rng.shuffle(self.dataset)

        if function_library_path:
            self.function_library = self._load_json(function_library_path)
        else:
            self.function_library = {}

        self.max_steps = max_steps
        self.render_mode = render_mode
        self.reward_fn = reward_fn or exact_match_score

        # Current episode state
        self.current_idx = 0
        self.current_step = 0
        self.current_query = ""
        self.current_functions: list[dict] = []
        self.target_calls: list[dict] = []
        self.action_history: list[object] = []

        # Action space: function name + arguments
        self.action_space = Dict(
            {
                "function": Text(max_length=128),
                "arguments": Dict({}),  # will be updated per-step
            }
        )

        # Observation space
        self.observation_space = Dict(
            {
                "query": Text(max_length=8192),
                "function_schemas": Text(max_length=65536),
                "step": Discrete(max_steps + 1),
            }
        )

    @staticmethod
    def _load_dataset(path: str | Path) -> list[dict]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        rows: list[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    @staticmethod
    def _load_json(path: str | Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _get_obs(self) -> dict:
        return {
            "query": self.current_query,
            "function_schemas": json.dumps(self.current_functions, ensure_ascii=False),
            "step": self.current_step,
        }

    def _get_info(self) -> dict:
        return {
            "target_calls": self.target_calls,
            "action_history": self.action_history,
            "total_samples": len(self.dataset),
            "current_idx": self.current_idx,
        }

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[ObsType, dict]:
        """Reset environment to next dataset sample.

        If options contains "index", uses that dataset row directly.
        Otherwise advances to the next sample.
        """
        super().reset(seed=seed)

        if options and "index" in options:
            idx = options["index"]
        else:
            idx = self.current_idx % max(len(self.dataset), 1)

        row = self.dataset[idx]
        self.current_idx = idx + 1
        self.current_step = 0
        self.action_history = []

        self.current_query = row.get("query", "")
        self.target_calls = row.get("ground_truth", {}).get("calls", [])

        # Build function schema list for the agent to choose from
        retrieved = row.get("retrieved_functions", [])
        self.current_functions = []
        for fn_name in retrieved:
            if fn_name in self.function_library:
                self.current_functions.append(self.function_library[fn_name])

        return self._get_obs(), self._get_info()

    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict]:
        """Execute one step: evaluate agent's function call.

        Args:
            action: A call with function and arguments, or a list of calls.

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        self.current_step += 1
        self.action_history.append(action)

        calls = parse_action(action)
        reward = (
            0.0 if calls is None else float(self.reward_fn(calls, self.target_calls))
        )

        terminated = reward >= 1.0  # correct on first try
        truncated = self.current_step >= self.max_steps

        info = self._get_info()
        info["predicted_calls"] = calls
        info["reward"] = reward

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        """Render current episode state."""
        if self.render_mode == "ansi":
            output = [
                f"Step: {self.current_step}/{self.max_steps}",
                f"Query: {self.current_query[:80]}...",
                f"History: {len(self.action_history)} actions",
            ]
            return "\n".join(output)
        return None

    def close(self):
        pass
