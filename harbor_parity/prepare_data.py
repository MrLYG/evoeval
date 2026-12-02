"""Write the EvoEval_difficult data file for the Harbor parity runs.

Loads the items with the original loader (evoeval.data.get_evo_eval, release v0.1.0) and
applies the same fixes and exclusion as the Harbor adapter (harbor_parity/fixes.py, issue #2).
The result is used through the original's EVOEVAL_OVERRIDE_PATH option.

Usage:
    python harbor_parity/prepare_data.py --out harbor_parity/data
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DATASET = "EvoEval_difficult"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if os.environ.get("EVOEVAL_OVERRIDE_PATH"):
        sys.exit("Unset EVOEVAL_OVERRIDE_PATH: this script reads the released data.")

    from evoeval.data import get_evo_eval
    from harbor_parity.fixes import EXCLUDED, apply_fixes

    problems = get_evo_eval(DATASET)
    items = [apply_fixes(p) for tid, p in problems.items() if tid not in EXCLUDED]
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{DATASET}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"Wrote {len(items)} items (excluded: {sorted(EXCLUDED)}) to {args.out}")


if __name__ == "__main__":
    main()
