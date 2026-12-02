# Harbor parity: original side

This branch (`harbor-parity-v2`, from `d5ca310`) runs the original side of the parity experiment of the Harbor adapter `evoeval-autoadapter` (EvoEval_difficult). The original evaluates a model with one chat call per item; here a CLI agent (codex) takes the place of that call, and the agent's answer goes through the original's own steps.

## What runs

1. `prepare_data.py` loads EvoEval_difficult with `evoeval.data.get_evo_eval` (data release v0.1.0) and applies the fixes of `fixes.py`: corrected references for `EvoEval/23` and `EvoEval/32` and the exclusion of `EvoEval/73` (issue #2). The Harbor adapter uses the same file. Result: 99 items in `harbor_parity/data/EvoEval_difficult.jsonl`, used through the original's `EVOEVAL_OVERRIDE_PATH` option.
2. `make_agent_tasks.py` writes one folder per item that `harbor run` can start. The agent's instruction is the original's chat prompt for API models (`OpenAIChatDecoder.generation_template` in `codegen/model.py`, filled with `prompt.strip()`) plus the line `Write the completed code to /workspace/solution.py.`. The sandbox is `python:3.9-slim-bookworm` (pinned digest) with no internet during the agent run (only the model endpoint). These are the instruction and the sandbox of the Harbor tasks.
3. `harbor run ... --disable-verification` runs codex in each folder and collects `/workspace/solution.py`. The agent class is `harbor_parity/codex_sandboxed.py`: Harbor's codex agent, with codex's own sandbox for the agent's shell commands (`--sandbox workspace-write`, no network) instead of `--dangerously-bypass-approvals-and-sandbox`. The model endpoint must stay reachable for codex, and Harbor writes the model key into the sandbox; without codex's sandbox, agents used the key to call other models and web-search tools through the endpoint (seen in test runs). The Harbor side uses the same class.
4. `collect_and_score.py` writes each answer as the original's sample layout (`EvoEval_<n>/0.py`; a missing file is an empty answer), runs `tool/sanitize.py --whole-file` and `evoeval/evaluate.py`, and writes `result.json` with pass@1 (base tests, one sample per item) and the per-item status.

## Changes to the original code on this branch

- `tool/sanitize.py --whole-file`: the agent's answer is a whole file, not a chat reply. The original sanitize keeps only the target function (plus the prompt's prefix), which drops the answer's own imports and helper functions. `--whole-file` keeps the whole file and still puts the prompt's prefix in front.
- `evoeval/eval_test/__init__.py` (`untrusted_check`) and `evoeval/eval_test/_isolated.py`: the answer runs in a fresh process that gets only the code, the inputs and the time limits (as the user `nobody` when the evaluator runs as root), and returns only plain data. The original's forked child held the expected outputs and the shared result flags, so an answer that does no work could pass (read the expected outputs from the caller's frame, or return an object whose `==` is always true). The comparison, special-case checks, time limits, memory limit and the stop at the first failing input are unchanged; honest answers get the same verdicts.
- `harbor_parity/`: the scripts above.

The Harbor adapter's verifier runs the same `evoeval` package (copied into its `tests/evoeval_parity/`) and the same sanitize function.

## Reproduce

```bash
git clone -b harbor-parity-v2 https://github.com/MrLYG/evoeval.git && cd evoeval
uv venv --python 3.9 .venv && source .venv/bin/activate
uv pip install -r harbor_parity/requirements.txt
export DAYTONA_API_KEY=... OPENAI_API_KEY=... OPENAI_BASE_URL=...   # endpoint that serves the model
python harbor_parity/prepare_data.py --out harbor_parity/data
harbor_parity/run_parity.sh run1 25      # then run2, run3
cat harbor_parity/runs/run1/score/result.json
```

`run_parity.sh` uses Harbor 0.27.0 through `uvx`, codex 0.172.0 and the model `deepseek-v4.1-flash` (served as `deepseek-v4-1-flash-261017`; override with `HARBOR`, `CODEX_VERSION`, `MODEL`). It runs the agent class `codex_sandboxed:CodexSandboxed` (see step 3) and passes codex the config `CODEX_CONFIG`, which keeps the model key and endpoint variables out of the agent's shell environment. The Harbor side uses the same class and config. The agent setup timeout is tripled on both sides (installing codex is slow when many sandboxes start at once). `TASK_IDS="difficult-0 difficult-5"` runs a subset.

## Results (2026-12-02)

All 99 tasks, 3 runs on each side, codex 0.172.0 with `deepseek-v4.1-flash` (served as `deepseek-v4-1-flash-261017`), Harbor 0.27.0, Daytona.

| Side | Runs (pass@1 %) | Mean ± sample SEM |
|---|---|---|
| Original (this branch, `run_parity.sh`) | 67.68, 68.69, 65.66 | 67.34 ± 0.89 |
| Harbor (adapter `evoeval-autoadapter`) | 66.67, 67.68, 68.69 | 67.68 ± 0.58 |

The run ranges overlap. Per-task results of every run are in the parity results upload (`results_collection/`), linked from the adapter's `parity_experiment.json`.
