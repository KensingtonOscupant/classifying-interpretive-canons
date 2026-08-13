# Classifying Interpretive Canons

A benchmark evaluating the ability of LLMs to classify interpretive canons.

<p align="center">
  <b><a href="https://huggingface.co/collections/felix453/interpretive-canons">Data</a></b>
        
  <b><a href="https://wandb.ai/icml-2026-ai4law/classifying-interpretive-canons-camera-ready/weave/evaluations?view=evaluations_default">Evaluation runs</a></b>
        
  <b><a href="https://arxiv.org/abs/xxx">Paper</a></b>
</p>



This repository contains the

1. **Evaluation infrastructure:** the code used to run and score the model
  evaluations.
2. **Pipeline for constructing the benchmark datasets:** a single script that rebuilds the benchmark from the
  raw annotation exports and assembles the released dataset forms.

Set up the project with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
cp .env.example .env   # fill in PROJECT_NAME and provider keys
```

The following environment variables have to be set:

| Variable | Purpose |
| --- | --- |
| `PROJECT_NAME` | Weave project name passed to `weave.init()`, can be chosen freely. |
| `JUDGE_LLM` | Litellm model id for the LLM-as-judge scorer. |
| `OPENROUTER_API_KEY` | API key for all models routed via OpenRouter (picked up by litellm; in the paper: `openrouter/google/gemini-3.5-flash-lite`, `openrouter/minimax/minimax-m3`). |
| `DEEPSEEK_API_KEY` | API key for `deepseek/*` models (picked up by litellm). |

Add provider keys only for the models you actually run. Litellm routes by prefix, so e.g. `anthropic/*` models need `ANTHROPIC_API_KEY`, etc.

---

## 1. Dataset construction

To rebuild the benchmark from source, run:

```bash
uv run python generate_datasets.py
```

Outputs:

- `data/arguments/**`, `data/deutungen/**` — the eight subtask files, each split into
`train` / `validation` / `test`. This is the benchmark the results are computed on;
it is also what the evaluation infrastructure reads.
- `dataset_release/instances/` — the instance-level benchmark (one file per subtask/split)
- `dataset_release/decisions/decisions.jsonl` — the decision-level form
- `dataset_release/MANIFEST.json`.

Useful flags: `--no-rebuild` (validate/assemble the current `data/` without running the
builders), `--skip-verify` (skip the `git diff` reproduction check), `--out DIR`.

## 2. Evaluation infrastructure

| File                                         | Role                                                                                                  |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `enums.py`                                   | The eight subtasks (`Category`), grouped into the two families (`CategoryType`), and `Split`.         |
| `config.py`                                  | Per-run configuration (model, split, subtask, prompt setup, temperature).                             |
| `utilities.py`                               | Prompt loading (`prompts/<model_slug>/<prompt_setup>/<name>.txt`) and bootstrap confidence intervals. |
| `model.py`                                   | The `Classifier` that queries an LLM (via instructor/litellm) for one subtask.                        |
| `scorer.py`                                  | `BinaryScorer` and the LLM-as-judge `BinaryJudgeScorer` (statutory reference).                        |
| `setup.py`                                   | Publishes the datasets, evaluation objects, and leaderboards to Weave (run once per project).         |
| `eval.py`                                    | Runs one model × subtask × split against a published evaluation object.                               |
| `prompts/`                                   | All expert and GEPA-optimized system/user prompts, per model.                                         |


Typical flow: run `wandb login` to log in to your W&B Weave account. Then, configure `.env`, run `setup.py` once to publish the evaluation objects. You can then run `eval.py` per cell:

```bash
uv run python eval.py --cfg.category geschichte --cfg.split test \
  --cfg.llm_name deepseek/deepseek-v4-pro --cfg.prompt_setup gepa_with_seed_prompt
```

or run `run_all_evals.sh`to run all evals at once.