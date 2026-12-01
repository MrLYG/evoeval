#!/bin/bash
# One original-side parity run of EvoEval_difficult with a Harbor agent as the "model".
#
#   harbor_parity/run_parity.sh <run-name> [harbor run options...]
#
# Needs: Python 3.9 with this repository's requirements at the versions of the authors'
# image evoeval/evoeval (evalplus==0.2.0, numpy==1.26.4, ...), the Harbor CLI
# (HARBOR, default: uvx --python 3.12 --from "harbor[daytona]==0.27.0" harbor),
# DAYTONA_API_KEY, OPENAI_API_KEY and OPENAI_BASE_URL.
set -euo pipefail

RUN=${1:?run name}; shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$REPO/harbor_parity/runs}
DATASET=EvoEval_difficult
PYTHON=${PYTHON:-python3}
HARBOR=${HARBOR:-uvx --python 3.12 --from harbor[daytona]==0.27.0 harbor}
AGENT=${AGENT:-codex}
MODEL=${MODEL:-openai/deepseek-v4.1-flash}
AGENT_VERSION=${AGENT_VERSION:-0.172.0}
N=${N:-25}

TASKS=$OUT/$RUN/agent-tasks
SAMPLES=$OUT/$RUN/samples/$DATASET/${AGENT}-$(basename "$MODEL")
mkdir -p "$OUT/$RUN"
export LANG=C.UTF-8
# Optional: only the problems of $SUBSET_DATA/EvoEval_difficult.jsonl (EvoEval's own override).
if [ -n "${SUBSET_DATA:-}" ]; then export EVOEVAL_OVERRIDE_PATH=$SUBSET_DATA; fi

# 1. One agent task per problem: the chat decoders' prompt + the answer-file sentence.
"$PYTHON" "$REPO/harbor_parity/run_codex.py" prepare --dataset $DATASET --out "$TASKS"

# 2. The agent answers every problem in a sandbox of the task image (no internet except
#    the model). No verification here: scoring is the original's (steps 4-5).
$HARBOR run -p "$TASKS" -a "$AGENT" -m "$MODEL" --ak version="$AGENT_VERSION" \
    -e daytona -n "$N" -y --disable-verification \
    -o "$OUT/$RUN" --job-name agent-job "$@"

# 3. Each agent's /workspace/solution.py becomes the reply in generate.py's folder layout.
"$PYTHON" "$REPO/harbor_parity/run_codex.py" collect --dataset $DATASET \
    --job "$OUT/$RUN/agent-job" --workdir "$SAMPLES"

# 4-5. The original steps, unchanged (sanitize.py run per sample, see sanitize_each.py).
cd "$REPO"
"$PYTHON" harbor_parity/sanitize_each.py --folder "$SAMPLES" --dataset $DATASET
"$PYTHON" evoeval/evaluate.py --dataset $DATASET --samples "$SAMPLES-sanitized" \
    | tee "$OUT/$RUN/evaluate.log"

# 6. The isolated re-check that the Harbor tasks also apply (EvoEval's comparison, with the
#    answer run in a separate process), and the combined score: correct = both pass.
DATA=$("$PYTHON" -c "from evoeval.data import _ready_evo_eval_path as p; print(p('$DATASET'))")
"$PYTHON" harbor_parity/check_isolated.py --dataset $DATASET --data "$DATA" \
    --samples "$SAMPLES-sanitized" --out "$OUT/$RUN/isolated.json" > "$OUT/$RUN/isolated.log"
"$PYTHON" harbor_parity/score.py --evaluate "$SAMPLES-sanitized/eval_results.json" \
    --isolated "$OUT/$RUN/isolated.json" --out "$OUT/$RUN/scores.json"
