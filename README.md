# ToolFormer

ToolFormer studies how well a small language model can turn Vietnamese telecom questions into calls to network monitoring tools.

> Cho tôi biết tổng số cảnh báo trên toàn quốc từ ngày 01/06/2026 đến 30/06/2026.

The user wants the number of alarms across Vietnam in June. To answer, the model needs to choose the alarm counter, recognize the date range, and translate “toàn quốc” into the code for the whole country. The expected output is a request that another system can run.

```json
{
  "function": "ALARM_COUNT",
  "arguments": {
    "object_code": "VNM",
    "from_date": "2026-06-01",
    "to_date": "2026-06-30"
  }
}
```

A model can pick the right tool and still give the wrong answer by asking for the wrong region or time period. That distinction shapes how we train and evaluate it.

## How it works

1. **Find likely tools.** A retriever searches the function catalog using the Vietnamese question. It gives the model a short list of tools, their arguments, and relevant values.
2. **Learn from examples.** Supervised training shows Qwen3-4B what a correct call looks like. Some questions require several calls. Others have no suitable tool, so the right response is to make no call.
3. **Learn from mistakes.** We compare candidate calls with a reference answer. A partially correct call can earn credit for choosing the right tool, while an exact match also requires the right arguments.
4. **Measure each step.** We check whether retrieval found the tool, whether the model chose it, and whether the whole task succeeded. This helps locate where an answer went wrong.

## What we found

In a [comparison of 2,075 questions](docs/experiments/NUM-GENERATIONS-EVAL.md), the supervised baseline completed **24.2%** of tasks. A model trained with reward-conditioned examples and reinforcement learning completed **48.9%**. It chose the right function **61.5%** of the time, leaving a gap between finding the right tool and using it correctly.

## Explore the project

- [Data guide](data/README.md) explains the inputs and how to inspect a local dataset.
- [Experiment reports](docs/experiments/) cover retrieval, training choices, and evaluation.
- [Research notes](docs/research/) describe the training methods.
- [Scripts](scripts/) prepare and evaluate datasets. [Shared Python code](src/toolformer/) handles retrieval, Vietnamese text, and scoring.

The [notebooks](notebooks/) cover model training and evaluation. Model checkpoints are stored separately.
