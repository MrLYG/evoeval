# Harbor parity runner (original side)

This branch (`harbor-parity-v2`) adds one layer to EvoEval for the parity experiment of the
Harbor adapter `evoeval-autoadapter`: a command-line agent, run through
[Harbor](https://github.com/harbor-framework/harbor) in a sandbox, takes the place of the
model call of `codegen/generate.py`. The data loader (`evoeval/data.py`), the prompt
template (`codegen/model.py`, `OpenAIChatDecoder`), and the evaluator
(`evoeval/evaluate.py`) are the original code and are not changed.

## What differs from `codegen/generate.py` + `tool/sanitize.py`

| Step | Original | This runner |
|---|---|---|
| Solver | one chat-model call per item (`OpenAIChatDecoder`, system message "You are a helpful assistant.") | `codex@0.172.0` with the same model in a sandbox (plain `python:3.9-slim-bookworm` image, nothing else installed; no internet except the model endpoint), agent timeout 1800 s |
| Prompt | `"Please complete the following code snippet.\n```\n{prompt}\n```"` with `prompt.strip()` | the same text (read from `codegen/model.py`) + one line: ``Write your completed code to `/workspace/solution.py`.`` |
| Answer | the reply text | the file `/workspace/solution.py` (empty sample if the agent wrote none) |
| Reply step | `tool/sanitize.py`: cut the target function out of the reply, put the prompt's text before `def <entry_point>(` in front | the prompt's text before `def <entry_point>(` is put in front of the whole file (after leading `from __future__` imports); nothing is cut (`run.py sanitize`) |
| Scoring | `evoeval/evaluate.py`, default flags | the same, unchanged (`run.py evaluate`) |

Data: release v0.1.0 of `EvoEval_difficult`, with the fixes from issue #2 that the authors
confirm: EvoEval/23 counts all whitespace characters (1 of 65 tests changes); EvoEval/32 and
EvoEval/73 (wrong references) are left out → 98 items. The Harbor adapter uses the same data.

## Changes against the original

`git diff d5ca310..harbor-parity-v2` lists them: the new folder `harbor_parity/` and a note in
`README.md`. No file of the original is changed.

## Reproduce one run

```bash
python3.9 -m venv .venv && . .venv/bin/activate
pip install -r harbor_parity/requirements.txt
export DAYTONA_API_KEY=... OPENAI_BASE_URL=... OPENAI_API_KEY=...   # key for the parity model
PYTHON=python harbor_parity/run_parity.sh parity-out run1
```

The script prepares the tasks (`run.py prepare`), runs codex with `deepseek-v4.1-flash` on
Daytona with verification disabled (the answer file is downloaded as an artifact), collects
the answers in the layout of `codegen/generate.py`, applies the converted sanitize step and
scores with `evoeval/evaluate.py`. The last line prints pass@1 over the 98 items.
Repeat with run names `run2`, `run3` for the three runs of the parity experiment.


## Results (parity runs at commit `dcffced`, 2026-12-04)

`codex@0.172.0` + `deepseek-v4.1-flash` (served as `deepseek-v4-1-flash-261017`), 98 tasks, 3 runs per side,
Harbor 0.28.0 on Daytona.

| Side | Runs (pass@1, %) | Mean ± sample SEM |
|---|---|---|
| Original (this fork) | 67.35, 69.39, 66.33 | 67.69 ± 0.90 |
| Harbor adapter `evoeval-autoadapter` | 67.35, 68.37, 66.33 | 67.35 ± 0.59 |

The run ranges overlap. The Harbor side runs the generated tasks of the adapter:
`uvx --python 3.12 --from "harbor[daytona,adapter]==0.28.0" harbor run -p datasets/evoeval-autoadapter -a codex -m deepseek-v4.1-flash --ak version=0.172.0 -e daytona`.
To reproduce exactly, check out `dcffced` before running `harbor_parity/run_parity.sh`.
