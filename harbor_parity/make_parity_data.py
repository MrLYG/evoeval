"""Write the problem list of a Harbor parity run as an EVOEVAL_OVERRIDE_PATH folder.

    python harbor_parity/make_parity_data.py <out_folder> [EvoEval/N ...]

Without IDs it writes the Harbor parity set of EvoEval_difficult: every problem except
EvoEval/73 (excluded from the Harbor dataset: wrong reference) and EvoEval/22, EvoEval/23
and EvoEval/32 (the Harbor dataset corrects their references; here they would be scored as
published). The records are copied unchanged from the released data.
"""
import json
import os
import sys

os.environ.pop("EVOEVAL_OVERRIDE_PATH", None)  # read the released data, as published

from evoeval.data import _ready_evo_eval_path  # noqa: E402

DATASET = "EvoEval_difficult"
NOT_IN_PARITY = {"EvoEval/22", "EvoEval/23", "EvoEval/32", "EvoEval/73"}

out = sys.argv[1]
ids = set(sys.argv[2:])
with open(_ready_evo_eval_path(DATASET)) as f:
    lines = {json.loads(line)["task_id"]: line for line in f if line.strip()}
missing = ids - set(lines)
if missing:
    sys.exit(f"unknown IDs: {sorted(missing)}")
keep = [t for t in lines if (t in ids if ids else t not in NOT_IN_PARITY)]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"{DATASET}.jsonl"), "w") as f:
    f.writelines(lines[t] if lines[t].endswith("\n") else lines[t] + "\n" for t in keep)
print(f"{len(keep)} problems -> {out}/{DATASET}.jsonl")
