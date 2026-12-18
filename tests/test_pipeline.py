import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import build_datasets
from scripts.build_datasets import build_grpo_dataset
from scripts.validate_dataset import check_ground_truth, validate_all
from toolformer.nemo_gym_env import TelecomFunctionCallingEnv, partial_function_score
from toolformer.nemo_gym_env.rewards import exact_match_score
from toolformer.retrieval import FunctionRetriever


class PipelineTests(unittest.TestCase):
    def test_vietnamese_retrieval(self):
        library = {
            "traffic": {"description": "Lưu lượng"},
            "alarm": {"description": "Cảnh báo"},
            "billing": {"description": "Cước phí"},
        }
        self.assertEqual(
            FunctionRetriever(library).retrieve("cuoc phi", k=1), ["billing"]
        )

    def test_grpo_record(self):
        target = {"calls": [], "reasoning": "Không có công cụ phù hợp"}
        sample = {"query": "Ngày mai có mưa không?", "ground_truth": target}
        (record,) = build_grpo_dataset([sample], {}, {})
        self.assertIn(sample["query"], record["prompt"])
        self.assertEqual(json.loads(record["ground_truth"]), target)

    def test_invalid_calls(self):
        sample = {"ground_truth": {"calls": "bad", "reasoning": ""}}
        self.assertTrue(check_ground_truth(sample))

    def test_reward_checks_arguments(self):
        calls = [{"function": "traffic", "arguments": {"cell": 1}}]
        wrong = [{"function": "traffic", "arguments": {"cell": 2}}]
        self.assertEqual(exact_match_score(calls, calls), 1)
        self.assertEqual(exact_match_score(wrong, calls), 0)

    def test_zero_results_and_cached_encoder(self):
        with TemporaryDirectory() as directory:
            cached = Path(directory) / "shared"
            cached.mkdir()
            with FunctionRetriever(
                {"billing": {}}, encoder_model="shared", encoder_cache_dir=directory
            ) as retriever:
                retriever._encoder = object()
                self.assertEqual(retriever.retrieve("billing", k=0), [])
                self.assertEqual(retriever.retrieve_with_scores("billing", k=0), [])
            self.assertTrue(cached.exists())

    def test_partial_credit_matches_each_target_once(self):
        alarm = {"function": "alarm", "arguments": {}}
        traffic = {"function": "traffic", "arguments": {"cell": 1}}
        targets = [alarm, traffic]
        self.assertEqual(partial_function_score([alarm, alarm], targets), 0.5)
        self.assertEqual(partial_function_score([alarm], targets), 0.5)
        self.assertEqual(partial_function_score([traffic, alarm], targets), 1)

    def test_evaluation_distinguishes_abstention_from_invalid_output(self):
        with TemporaryDirectory() as directory:
            data = Path(directory) / "test.jsonl"
            data.write_text(json.dumps({"ground_truth": {"calls": []}}))
            env = TelecomFunctionCallingEnv(data)
            for action, score in [
                ({"function": "", "arguments": {}}, 1),
                (None, 0),
                ({"function": "bad", "arguments": []}, 0),
            ]:
                env.reset()
                self.assertEqual(env.step(action)[1], score)

    def test_bad_rows_are_reported_without_stopping_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "function_schema_train",
                "function_schema_test",
                "function_library",
                "argument_values",
            ):
                (root / f"{name}.json").write_text("{}")
            (root / "train_dataset.jsonl").write_text(
                '[]\n{"ground_truth":null}\n{"ground_truth":{"calls":[null]}}\n'
            )
            (root / "test_dataset.jsonl").write_text("")
            self.assertEqual(validate_all(directory)["summary"]["failed"], 3)

    def test_failed_validation_preserves_existing_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("function_library", "argument_values"):
                (root / f"{name}.json").write_text("{}")
            data = root / "empty.jsonl"
            data.touch()
            previous = root / "sft_dataset.jsonl"
            previous.write_text("previous")
            args = [
                "build_datasets",
                "--input-base",
                str(data),
                "--input-failures",
                str(data),
                "--output-dir",
                directory,
            ]
            with (
                patch("sys.argv", args),
                patch("scripts.build_datasets.validate_rctp", return_value=["invalid"]),
                self.assertLogs(level="ERROR"),
                self.assertRaises(SystemExit),
            ):
                build_datasets.main()
            self.assertEqual(previous.read_text(), "previous")
            self.assertFalse((root / "grpo_dataset.jsonl").exists())

    def test_batch_evaluation(self):
        from toolformer.nemo_gym_env.eval import evaluate

        with (
            TemporaryDirectory() as directory,
            patch("toolformer.nemo_gym_env.eval.OpenAI") as client,
        ):
            data = Path(directory) / "test.jsonl"
            library = Path(directory) / "library.json"
            library.write_text("{}")
            data.write_text('{"ground_truth":{"calls":[]}}\n' * 2)
            create = client.return_value.chat.completions.create
            create.side_effect = [
                SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )
                for content in ('{"function":"","arguments":{}}', "invalid")
            ]
            scores = evaluate(data, library)
            for key in ("exact_accuracy", "mean_partial_score", "mean_combined_score"):
                self.assertEqual(scores[key], 0.5)
