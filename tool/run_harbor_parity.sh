#!/bin/bash
# harbor-parity: one original-side parity run of EvoEval_difficult with mini-swe-agent.
#
# usage: tool/run_harbor_parity.sh <run_dir> [shards]
#
# Environment:
#   GEN_PYTHON   Python >= 3.10 with requirements-harbor-parity-gen.txt
#   EVAL_PYTHON  Python 3.9 with requirements-harbor-parity-eval.txt
#   DAYTONA_API_KEY, OPENAI_API_KEY (the agent's model key), OPENAI_BASE_URL (the model endpoint)
#   HARBOR_PARITY_AGENT_MODEL (default openai/deepseek-v4.1-flash)
#   HARBOR_PARITY_LABELS (optional JSON object of Daytona sandbox labels)
#   HARBOR_PARITY_TASK_IDS (optional, space-separated, e.g. "EvoEval/0 EvoEval/5": only these items)
#
# Steps: the data with the Harbor adapter's fix and exclusions (tool/harbor_parity_data.py);
# the original runner (codegen/generate.py, greedy, one sample) with the mini-swe-agent backend,
# in <shards> processes split by the runner's own --id-range; the answer files to code
# (tool/sanitize.py --agent-files); the original evaluator (evoeval/evaluate.py, defaults).
# Run it again with the same <run_dir> to finish items whose sandbox failed (--resume).
set -euo pipefail
RUN_DIR=$(realpath -m "$1")
SHARDS=${2:-30}
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HARBOR_PARITY_AGENT_MODEL=${HARBOR_PARITY_AGENT_MODEL:-openai/deepseek-v4.1-flash}
export HARBOR_PARITY_LOG_DIR="$RUN_DIR/agent_logs"
mkdir -p "$RUN_DIR"
cd "$REPO"

if [ ! -f "$RUN_DIR/data/EvoEval_difficult.jsonl" ]; then
  # shellcheck disable=SC2086
  env -u EVOEVAL_OVERRIDE_PATH "$EVAL_PYTHON" tool/harbor_parity_data.py "$RUN_DIR/data" ${HARBOR_PARITY_TASK_IDS:-}
fi
export EVOEVAL_OVERRIDE_PATH="$RUN_DIR/data"

pids=()
for ((s = 0; s < SHARDS; s++)); do
  lo=$(( s * 100 / SHARDS )); hi=$(( (s + 1) * 100 / SHARDS ))
  [ "$lo" -lt "$hi" ] || continue
  "$GEN_PYTHON" codegen/generate.py --model mini-swe-agent --bs 1 --temperature 0 --n_samples 1 \
    --greedy --dataset EvoEval_difficult --root "$RUN_DIR" --id-range "$lo" "$hi" --resume \
    > "$RUN_DIR/generate_shard_$s.log" 2>&1 &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then
  echo "Some shards failed (see $RUN_DIR/generate_shard_*.log); run this script again to resume." >&2
  exit 1
fi

SAMPLES="$RUN_DIR/EvoEval_difficult/mini-swe-agent_temp_0.0"
rm -rf "$SAMPLES-sanitized"
"$EVAL_PYTHON" tool/sanitize.py --folder "$SAMPLES" --dataset EvoEval_difficult --agent-files
"$EVAL_PYTHON" evoeval/evaluate.py --dataset EvoEval_difficult --samples "$SAMPLES-sanitized" | tee "$RUN_DIR/evaluate.log"
