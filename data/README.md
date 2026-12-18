# Working with the data

The scripts default to `data/generated/v2.0/`. Keep each dataset version in its own directory. The function library, argument codes, and examples need to agree with one another.

| Files | Purpose |
| --- | --- |
| `function_library.json`, `argument_values.json` | Available tools and accepted argument values |
| `function_schema_train.json`, `function_schema_test.json` | Functions assigned to each split |
| `train_dataset.jsonl`, `test_dataset.jsonl` | Questions paired with expected calls |
| `*_dataset_cleaned.jsonl`, `failures_dataset.jsonl` | Filtered examples and incorrect calls used to build training records |

Generated datasets and ZIP archives are local files. Restore them from a trusted copy before running data commands. Extract older archives separately to avoid overwriting newer data.

## Local checks

From the project root, use Python 3.12 and uv. The smoke tests use small examples and need no dataset or API keys.

```sh
uv run python -m unittest discover -s tests
uv run python scripts/inspect_dataset.py
uv run python scripts/validate_dataset.py
uv run python scripts/build_datasets.py --output-dir outputs/datasets
```

The last command writes four training formats to a separate directory. Without an explicit output directory, the builder writes into the dataset directory and can replace existing files.

For optional workflows, use `uv run --extra nemo` for NeMo Data Designer, `--extra generation` for the original generator, or `--extra hybrid` for embedding retrieval and token counts. Generation requires provider credentials.

See the [dataset notes in Vietnamese](../docs/DATASET.md) for the generation and cleaning process.
