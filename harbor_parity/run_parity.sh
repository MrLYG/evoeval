#!/bin/bash
# One parity run on the original side: codex in place of the model call, then the original's
# sanitize (--whole-file) and evaluator. Run from the repository root.
#
#   harbor_parity/run_parity.sh <run name> [n concurrent] [extra harbor run options...]
#
# Needs: Python 3.9 with harbor_parity/requirements.txt as `python`; Harbor 0.27.0
# (`uvx --python 3.12 --from "harbor[daytona,adapter]==0.27.0" harbor`); DAYTONA_API_KEY,
# OPENAI_API_KEY and OPENAI_BASE_URL (OpenAI-compatible endpoint that serves the model).
set -euo pipefail
RUN=${1:?run name}
N=${2:-25}
shift $(( $# > 1 ? 2 : 1 ))
HARBOR=${HARBOR:-uvx --python 3.12 --from harbor[daytona,adapter]==0.27.0 harbor}
MODEL=${MODEL:-deepseek-v4.1-flash}
CODEX_VERSION=${CODEX_VERSION:-0.172.0}
# The agent is Harbor's codex with codex's own sandbox for its shell commands
# (harbor_parity/codex_sandboxed.py: workspace-write, no network), so the agent cannot use the
# model key to call other models or tools through the model endpoint. Same on the Harbor side.
# Codex runs its shell commands without the model key and endpoint variables (codex
# shell_environment_policy). Same setting on the Harbor side.
CODEX_CONFIG=${CODEX_CONFIG:-'{"shell_environment_policy": {"inherit": "all", "ignore_default_excludes": false, "exclude": ["OPENAI_*", "*KEY*", "*TOKEN*", "*SECRET*"]}}'}
OUT=harbor_parity/runs/$RUN

[ -f harbor_parity/data/EvoEval_difficult.jsonl ] || python harbor_parity/prepare_data.py --out harbor_parity/data
python harbor_parity/make_agent_tasks.py --data-dir harbor_parity/data --out "$OUT/tasks" ${TASK_IDS:+--task-ids $TASK_IDS}
PYTHONPATH="$PWD/harbor_parity${PYTHONPATH:+:$PYTHONPATH}" $HARBOR run -p "$OUT/tasks" -a codex_sandboxed:CodexSandboxed -m "$MODEL" --ak version="$CODEX_VERSION" --ak "config=$CODEX_CONFIG" -e daytona \
  --agent-setup-timeout-multiplier 3 -n "$N" -y --disable-verification -o "$OUT" --job-name job "$@"
python harbor_parity/collect_and_score.py --job-dir "$OUT/job" --data-dir harbor_parity/data --out "$OUT/score"
