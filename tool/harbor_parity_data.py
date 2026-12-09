"""harbor-parity: write EvoEval_difficult with the fixes and exclusions of the Harbor adapter.

Issue #2 of this repository reports items of EvoEval_difficult whose reference is wrong. The
authors confirmed three of them (2025-06-06):

- EvoEval/23 ("Agreed that we should count all whitespace here"): the reference removes only
  the space character when ignore_whitespace is set. Fix: remove all whitespace
  (``''.join(string.split())``). It changes the expected output of one test input,
  ``'\\t\\n', True, False`` (2 -> 0).
- EvoEval/32 ("a problem with our gt method"): the bisection of the reference returns None on
  3 inputs whose interval ends have opposite signs, so a correct answer fails. No source shows
  the corrected reference: excluded.
- EvoEval/73 ("this is a problem with our gt solution"): the reference (and the first docstring
  example) give 5 where 4 changes suffice. No source shows the corrected reference: excluded.

Usage (with EVOEVAL_OVERRIDE_PATH unset, so that the pinned release is read):

    python tool/harbor_parity_data.py <out_dir> [<task_id> ...]   # task ids: only these items
    export EVOEVAL_OVERRIDE_PATH=<out_dir>   # for generate.py, sanitize.py and evaluate.py
"""

import json
import os
import sys

from evoeval.data import get_evo_eval

DATASET = "EvoEval_difficult"
EXCLUDED = ["EvoEval/32", "EvoEval/73"]
FIX_23_OLD = "string = string.replace(' ', '')"
FIX_23_NEW = "string = ''.join(string.split())"


def patched_problems():
    assert os.environ.get("EVOEVAL_OVERRIDE_PATH") is None, "unset EVOEVAL_OVERRIDE_PATH"
    problems = get_evo_eval(DATASET)
    assert len(problems) == 100
    p23 = problems["EvoEval/23"]
    assert p23["canonical_solution"].count(FIX_23_OLD) == 1
    p23["canonical_solution"] = p23["canonical_solution"].replace(FIX_23_OLD, FIX_23_NEW)
    for task_id in EXCLUDED:
        del problems[task_id]
    return problems


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    problems = patched_problems()
    only = sys.argv[2:]
    if only:  # a subset, for example the parity sanity check
        missing = [t for t in only if t not in problems]
        assert not missing, missing
        problems = {t: p for t, p in problems.items() if t in only}
    with open(os.path.join(out_dir, f"{DATASET}.jsonl"), "w") as f:
        for problem in problems.values():
            f.write(json.dumps(problem) + "\n")
    print(f"wrote {len(problems)} problems to {out_dir}/{DATASET}.jsonl")


if __name__ == "__main__":
    main()
