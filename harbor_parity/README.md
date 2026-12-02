# EvoEval with a command-line agent (Harbor parity, original side)

Base: `evo-eval/evoeval` `main` at `d5ca310` (code identical to v0.1.0, `51187ea`). This
branch adds the folder `harbor_parity/` and one `.gitignore` line (`harbor_parity/runs/`);
no file of EvoEval is changed (`git diff --stat d5ca310 HEAD`).

This branch adds one layer to EvoEval: a Harbor agent (Codex CLI) takes the place of the
model call of `codegen/generate.py`. Everything else is EvoEval as released (v0.1.0,
commit `51187ea`; `main` changes only the README after it):

| Step | EvoEval | This branch |
|---|---|---|
| Load the problems | `evoeval.data.get_evo_eval` | same |
| Prompt | `codegen/model.py`, `OpenAIChatDecoder.generation_template` filled with `prompt.strip()` | same text (read from `model.py`), plus one sentence: ``Save the completed code in `/workspace/solution.py`.`` |
| Answer | one chat-completion reply, written to `<Task>/0.py` | the agent works in a sandbox (no internet except the model) and its `/workspace/solution.py` is written to `<Task>/0.py`; no file = empty reply |
| Clean the reply | `tool/sanitize.py --eof` | same, unchanged, run per sample (`sanitize_each.py`); a reply that is not UTF-8 text, or on which `sanitize.py` fails, counts as an empty reply (EvoEval's scripts would crash; the Harbor tasks do the same) |
| Score | `evoeval/evaluate.py` (pass@1 on the base tests) | same, unchanged, plus an isolated re-check (below); a sample is correct when both pass |

`evaluate.py` can be passed without solving a problem: it runs a sample and compares its
outputs in the same process (sample code can replace `is_equal` or return a `str`/`int`
subclass whose `__eq__` is always true); its float comparison `np.allclose` broadcasts
(`[]` "equals" any float); and the special oracle of EvoEval/32 checks the answer against
inputs that the sample may have changed. Both parity sides therefore also run
`harbor_parity/check_isolated.py`: EvoEval's `get_groundtruth`, `is_equal` and special
oracles (same dispatch as `unsafe_execute`) in a process that never runs sample code, with
the original inputs and an equal-shape condition for float comparisons; the sample runs in
`run_isolated.py`, a fresh interpreter that returns its outputs as plain data. A sample is
correct when both pass. On honest samples the two agree (330 checked samples, including the
released GPT-4, GPT-4-Turbo and Claude-3 outputs: 52, 50, 50 either way); `score.py` reports
both and the combined pass@1. These changes do not touch EvoEval's files.

It is the original side of the parity experiment of the Harbor adapter
`evoeval-autoadapter` (EvoEval_difficult, 100 tasks). The Harbor side gives the same agent
the same text and scores its file with the same `sanitize.py` and `evaluate.py`, inside the
authors' image `evoeval/evoeval`.

## Files

- `harbor_parity/run_codex.py`: `prepare` writes one Harbor agent task per problem (the
  prompt above, the agent image, a 900 s agent limit, no internet); `collect` turns the
  agents' files into the sample folder layout of `codegen/generate.py`.
- `harbor_parity/environment/Dockerfile`: the agent's image (Python 3.9.17, the Python of
  the scorer image, with the scorer image's third-party packages).
- `harbor_parity/check_isolated.py`, `harbor_parity/run_isolated.py`: the isolated re-check
  (byte-identical to the files in the Harbor tasks' `tests/`).
- `harbor_parity/sanitize_each.py`: runs `tool/sanitize.py --eof` on each sample separately.
- `harbor_parity/score.py`: pass@1 of `evaluate.py`, of the re-check, and of both (a sample
  without an `evaluate.py` result counts as failed).
- `harbor_parity/run_parity.sh`: one run, all steps. `SUBSET_DATA=<folder>` runs only the
  problems of `<folder>/EvoEval_difficult.jsonl` (used for the sanity check).

## Reproduce

```bash
git clone -b harbor-parity-v2 https://github.com/MrLYG/evoeval.git && cd evoeval
uv venv --python 3.9 .venv && . .venv/bin/activate
uv pip install evalplus==0.2.0 numpy==1.26.4 tqdm==4.66.2 termcolor==2.4.0 appdirs==1.4.4 \
    tempdir==0.7.1 multipledispatch==1.0.0 wget==3.2
uv pip install --no-deps -e .
export DAYTONA_API_KEY=... OPENAI_API_KEY=... OPENAI_BASE_URL=...   # model gateway
for i in 1 2 3; do PYTHON=python harbor_parity/run_parity.sh run$i; done
```

Each run prints `pass@1` for `EvoEval_difficult` (the number of the paper's Table 2 and of
the leaderboard) from `evaluate.py`, then `score.py` prints the combined pass@1 (the
parity number) and leaves the samples, `eval_results.json`, `isolated.json` and
`scores.json` under `harbor_parity/runs/run<i>/`. The parity runs used codex@0.172.0 with
`openai/deepseek-v4.1-flash` (served as `deepseek-v4-1-flash-261017`) through an
OpenAI-compatible gateway, Harbor 0.27.0 and Daytona sandboxes.

## Results

Parity runs of this branch (codex@0.172.0, `openai/deepseek-v4.1-flash`, all 100 problems):
pass@1 56.0, 54.0, 53.0 (mean 54.33 ± 0.88 sample SEM); `evaluate.py` alone gives the same
numbers. The Harbor side gave 55.0, 54.0, 57.0 (55.33 ± 0.88); the ranges overlap.
