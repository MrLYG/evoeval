#!/bin/bash
# Original side of the Harbor parity runs: EvoEval's own code generation script with the
# added `mini-swe-agent` model, split into N workers by --id-range, then EvoEval's own
# evaluation of the generated folder.
#
# Usage: harbor_parity/run_original.sh <new_out_dir> [dataset] [n_workers]
# Needs OPENAI_API_KEY and OPENAI_BASE_URL (the model endpoint) and AGENT_USER (the
# non-root user that runs the agent, see setup_machine.sh) in the environment.
# EVOEVAL_OVERRIDE_PATH: a folder with a <dataset>.jsonl that lists the problems to run
# (see make_parity_data.py). Optional: MINI_SWE_AGENT_MODEL, AGENT_TIMEOUT_SEC,
# ORIGINAL_LIB_DIR (root-only folder with evalplus, see setup_machine.sh; default /root/pylib).
# While agents run, generation reads the problems under the neutral name `problems`, so that
# the agents (which can see other processes' command lines) are not told the benchmark.
set -euo pipefail
OUT=$(realpath -m "$1")
DATASET=${2:-EvoEval_difficult}
N=${3:-16}
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$REPO:${ORIGINAL_LIB_DIR:-/root/pylib}"
: "${AGENT_USER:?set AGENT_USER to the user whose home holds the agent install}"
: "${OPENAI_API_KEY:?}" "${OPENAI_BASE_URL:?}" "${EVOEVAL_OVERRIDE_PATH:?}"
if [ -e "$OUT" ]; then
    echo "$OUT exists; use a new output folder for each run." >&2
    exit 1
fi
mkdir -p "$OUT/logs" "$OUT/agent_logs" "$OUT/data"
cp "$EVOEVAL_OVERRIDE_PATH/$DATASET.jsonl" "$OUT/data/$DATASET.jsonl"
cp "$EVOEVAL_OVERRIDE_PATH/$DATASET.jsonl" "$OUT/data/problems.jsonl"
export EVOEVAL_OVERRIDE_PATH="$OUT/data"

IDS=$(python3 -c "from evoeval.data import get_evo_eval; print(' '.join(t.split('/')[1] for t in get_evo_eval('$DATASET')))")
read -r -a ids <<< "$IDS"
TOTAL=${#ids[@]}
STEP=$(( (TOTAL + N - 1) / N ))
echo "$(date -u +%FT%TZ) start: $TOTAL problems, $N workers" | tee "$OUT/logs/run.log"

pids=()
for ((w = 0; w < N; w++)); do
    first=$(( w * STEP )); [ "$first" -ge "$TOTAL" ] && break
    last=$(( (w + 1) * STEP - 1 )); [ "$last" -ge "$TOTAL" ] && last=$(( TOTAL - 1 ))
    lo=${ids[$first]}; hi=$(( ${ids[$last]} + 1 ))
    AGENT_LOG_DIR="$OUT/agent_logs/w$w" python3 "$REPO/codegen/generate.py" \
        --model mini-swe-agent --bs 1 --temperature 0 --n_samples 1 --greedy \
        --dataset problems --root "$OUT" --id-range "$lo" "$hi" \
        > "$OUT/logs/generate_w$w.log" 2>&1 &
    pids+=("$!")
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "$(date -u +%FT%TZ) generation done (worker failure: $fail)" | tee -a "$OUT/logs/run.log"
if [ "$fail" != 0 ]; then
    echo "A generation worker failed (see $OUT/logs/generate_w*.log); not evaluating." >&2
    exit 1
fi

python3 -m evoeval.evaluate --dataset "$DATASET" \
    --samples "$OUT/problems/mini-swe-agent_temp_0.0" --parallel 1 \
    2>&1 | tee "$OUT/logs/evaluate.log"
echo "$(date -u +%FT%TZ) evaluation done" | tee -a "$OUT/logs/run.log"
