# EvoEval parity runs with a Harbor agent

This folder is the original side of the parity experiment for the Harbor adapter
`evoeval-autoadapter-v2` (EvoEval_difficult, 100 problems). It keeps EvoEval's data loading,
prompt, post-processing and scorer, and changes only the model call: a Harbor agent
(here codex) answers each problem in a sandbox instead of one model call.

| Step | EvoEval | This folder |
|---|---|---|
| Problems | `evoeval.data.get_evo_eval("EvoEval_difficult")` (release v0.1.0) | the same call |
| Prompt | `codegen/model.py` `OpenAIChatDecoder`: `"Please complete the following code snippet.\n```\n{prompt.strip()}\n```"` | the same text (read from `codegen/model.py`) plus one line: ``Save the completed code to `/workspace/solution.py`.`` |
| Answer | the model's reply, saved as `<root>/<dataset>/<run>/EvoEval_<n>/0.py` | the agent's `/workspace/solution.py`, saved at the same place (a missing or non-UTF-8 file is saved empty) |
| Post-processing | `tool/sanitize.py --eof` | the same |
| Scoring | `python -m evoeval.evaluate` in the image `evoeval/evoeval` | `harbor/isolated_evaluate.py` in the same image: `evoeval.evaluate` with the tested code isolated from the expected outputs (see that file), `--parallel` = half of the sandbox's CPUs |

Files:

- `agent_generate.py`: writes one minimal Harbor task per problem (`instruction.md` = the
  message above, `environment/` = `agent-env/Dockerfile`, no network for the agent except its
  model endpoint, answer collected from `/workspace/solution.py`), runs `harbor run` on them
  with verification disabled, and copies the answers into EvoEval's sample layout.
- `agent-env/Dockerfile`: the agent's sandbox (`python:3.9-slim-bookworm`, pinned; Python 3.9 as
  in EvoEval's image).
- `isolated_evaluate.py`: `evoeval.evaluate` with the tested code isolated from the expected
  outputs (EvoEval's checker lets a function read them from its caller's frame).
- `score_in_image.py` and `scoring.Dockerfile`: run `sanitize.py --eof` and
  `isolated_evaluate.py` in EvoEval's image `evoeval/evoeval@sha256:47479ef7…` on a Daytona
  sandbox (4 CPUs, `--parallel 2`). The equivalent `docker run` command is in the file.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), Harbor 0.27.0, a Daytona key
(`DAYTONA_API_KEY`), and an OpenAI-compatible endpoint for the model
(`OPENAI_API_KEY`, `OPENAI_BASE_URL`). Run from the repository root.

```bash
HARBOR='uvx --python 3.12 --from harbor[daytona,adapter]==0.27.0 harbor'
RUN=codex-deepseek-v4.1-flash-run1

# 1. The agent answers all 100 problems (14 at a time).
uv run --no-project --python 3.12 --with wget --with tempdir --with appdirs \
  python harbor/agent_generate.py run --dataset EvoEval_difficult --work runs/work \
  --job-name $RUN --harbor "$HARBOR" -- \
  -a codex -m openai/deepseek-v4.1-flash --ak version=0.172.0 -e daytona -n 14

# Trials that broke outside the agent (sandbox errors) are run again:
#   $HARBOR job resume -p runs/work/jobs/$RUN -f <ErrorType>

# 2. Put the answers into EvoEval's sample layout.
uv run --no-project --python 3.12 --with wget --with tempdir --with appdirs \
  python harbor/agent_generate.py collect --dataset EvoEval_difficult --work runs/work \
  --job-name $RUN --root runs/samples

# 3. Score with EvoEval's sanitize.py and evaluate.py in EvoEval's image.
uv run --no-project --python 3.12 --with "harbor[daytona]==0.27.0" \
  python harbor/score_in_image.py --dataset EvoEval_difficult \
  --samples runs/samples/EvoEval_difficult/$RUN
# -> pass@1, and runs/samples/EvoEval_difficult/$RUN-sanitized/{eval_results.json,summary.json}
```

The Harbor side runs the same agent on the adapter's tasks:

```bash
$HARBOR run -p datasets/evoeval-autoadapter-v2 -a codex -m openai/deepseek-v4.1-flash \
  --ak version=0.172.0 -e daytona -n 14
```

## Results (2026-12-01)

codex@0.172.0 with `deepseek-v4.1-flash` (served as `deepseek-v4-1-flash-261017`), EvoEval_difficult, all 100
problems, 3 runs per side. pass@1 (%):

| Side | Runs | Mean ± sample SEM |
|---|---|---|
| Original (this folder) | 53.0, 56.0, 56.0 | 55.00 ± 1.00 |
| Harbor adapter | 55.0, 54.0, 57.0 | 55.33 ± 0.88 |

The run ranges overlap. Runs on this side used 14 (run 1) and 10 (runs 2 and 3) agents at a time
(`-n`), and `score_in_image.py` with its defaults (4 CPUs, `--parallel 2`).
