#!/usr/bin/env bash
# One original-side parity run: a Harbor agent in place of the model call.
#
#   harbor_parity/run_parity.sh <out_dir> <run_name> [extra harbor run args...]
#
# Needs: Python 3.9 with harbor_parity/requirements.txt (PYTHON, default python3.9),
# uv (for Harbor 0.28.0), DAYTONA_API_KEY, OPENAI_BASE_URL and OPENAI_API_KEY
# (a key that serves only the parity model).
set -euo pipefail
OUT=$(realpath -m "${1:?out dir}"); RUN=${2:?run name}; shift 2
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.9}
MODEL=${PARITY_MODEL:-deepseek-v4.1-flash}
AGENT_VERSION=${CODEX_VERSION:-0.172.0}
HARBOR=(uvx --python 3.12 --from "harbor[daytona,adapter]==0.28.0" harbor)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
SAMPLES="$OUT/samples/$RUN/EvoEval_difficult/codex-${MODEL}_temp_0.0"

# 1. Patched dataset (issue #2: EvoEval/23 fixed, /32 and /73 excluded) + agent tasks
# (set IDS="0 5 ..." for a subset, e.g. the sanity check)
[ -d "$OUT/tasks" ] || env -u EVOEVAL_OVERRIDE_PATH "$PY" harbor_parity/run.py prepare --out "$OUT" --ids ${IDS:-}
# 2. The agent answers each item in the task sandbox; its answer file is downloaded
"${HARBOR[@]}" run -p "$OUT/tasks" -a codex -m "$MODEL" --ak "version=$AGENT_VERSION" \
    -e daytona -n "${N_CONCURRENT:-30}" -y --disable-verification \
    -o "$OUT/jobs" --job-name "$RUN" "$@"
# 3. Answers in the layout of codegen/generate.py
"$PY" harbor_parity/run.py collect --job "$OUT/jobs/$RUN" --samples "$SAMPLES" --data "$OUT/data"
# 4. tool/sanitize.py converted for answer files
"$PY" harbor_parity/run.py sanitize --folder "$SAMPLES" --data "$OUT/data"
# 5. The original evaluator, unchanged (default flags)
"$PY" harbor_parity/run.py evaluate --data "$OUT/data" --samples "${SAMPLES}-sanitized"
