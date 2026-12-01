"""Combine EvoEval's verdicts with the isolated re-check, as the Harbor tasks do.

A sample counts as correct when evoeval/evaluate.py gives base_status "pass" and
check_isolated.py (EvoEval's comparison with the answer run in a separate process)
also passes. Prints pass@1 for each and for both, and writes per-task verdicts.

  python harbor_parity/score.py --evaluate <samples>/eval_results.json \
      --isolated <isolated.json> --out <scores.json>
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate", required=True, type=Path)
    ap.add_argument("--isolated", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    evaluate = json.loads(args.evaluate.read_text())["eval"]
    isolated = json.loads(args.isolated.read_text())
    tasks = {}
    for task_id in isolated:
        # A sample without an evaluate result counts as a failure, as in the Harbor tasks.
        entries = evaluate.get(task_id) or [{"base_status": "fail (no evaluate result)"}]
        a = entries[0]["base_status"] == "pass"
        b = isolated[task_id]["status"] == "pass"
        tasks[task_id] = {"evoeval": entries[0]["base_status"],
                          "isolated": isolated[task_id]["status"], "reward": int(a and b)}
    n = len(tasks)
    summary = {
        "n_tasks": n,
        "pass@1_evoeval": sum(t["evoeval"] == "pass" for t in tasks.values()) / n,
        "pass@1_isolated": sum(t["isolated"] == "pass" for t in tasks.values()) / n,
        "pass@1": sum(t["reward"] for t in tasks.values()) / n,
        "disagreements": sorted(t for t, v in tasks.items()
                                if (v["evoeval"] == "pass") != (v["isolated"] == "pass")),
    }
    args.out.write_text(json.dumps({"summary": summary, "tasks": tasks}, indent=1, sort_keys=True))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
