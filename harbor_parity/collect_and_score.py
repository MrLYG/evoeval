"""Original side of the Harbor parity runs: score the agents' answers with the original's steps.

Reads a Harbor job folder made from the tasks of make_agent_tasks.py, takes each trial's
/workspace/solution.py (collected by Harbor under artifacts/; a missing file is an empty answer),
writes it as the original's sample layout (<dir>/EvoEval_<n>/0.py), runs the original's
tool/sanitize.py with --whole-file, and scores the result with the original's
evoeval/evaluate.py. pass@1 = mean of base_status == "pass" (one sample per item).

Usage (Python 3.9 with harbor_parity/requirements.txt):
    python harbor_parity/collect_and_score.py --job-dir <harbor job dir> \
        --data-dir harbor_parity/data --out <output dir>
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET = "EvoEval_difficult"

# Errors that are not about the answer: such trials must be run again (harbor job resume -f).
INFRA_ERRORS = {
    "EnvironmentStartTimeoutError",
    "DaytonaError",
    "AgentSetupTimeoutError",
    "RewardFileNotFoundError",
}


def task_id_of(trial_result: dict) -> str:
    # task names look like evo-eval/original-side__difficult-12
    local = trial_result["task_name"].split("__")[-1]
    return "EvoEval/" + local.split("-")[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    items = {}
    for line in (args.data_dir / f"{DATASET}.jsonl").read_text().splitlines():
        if line.strip():
            it = json.loads(line)
            items[it["task_id"]] = it

    trials = {}
    for res_file in sorted(args.job_dir.glob("*/result.json")):
        res = json.loads(res_file.read_text())
        if "task_name" not in res:
            continue
        tid = task_id_of(res)
        if tid in trials:
            sys.exit(f"Two trials for {tid} in {args.job_dir}")
        exc = (res.get("exception_info") or {}).get("exception_type")
        trials[tid] = (res_file.parent, exc)

    infra = {tid: exc for tid, (_, exc) in trials.items() if exc in INFRA_ERRORS}
    if infra:
        sys.exit(f"Trials with infrastructure errors (resume them first): {infra}")

    if args.out.exists():
        shutil.rmtree(args.out)
    raw = args.out / "samples" / DATASET
    data = args.out / "data"
    raw.mkdir(parents=True)
    data.mkdir(parents=True)
    # The original evaluator needs a sample for every item of the data file: the data file
    # holds exactly the items of this job.
    with open(data / f"{DATASET}.jsonl", "w") as f:
        for tid in sorted(trials, key=lambda t: int(t.split("/")[1])):
            f.write(json.dumps(items[tid]) + "\n")

    missing = []
    for tid, (trial_dir, _) in trials.items():
        answer = trial_dir / "artifacts" / "workspace" / "solution.py"
        d = raw / tid.replace("/", "_")
        d.mkdir()
        if answer.is_file():
            shutil.copy(answer, d / "0.py")
        else:
            missing.append(tid)
            (d / "0.py").write_text("")

    env = dict(os.environ)
    env["EVOEVAL_OVERRIDE_PATH"] = str(data.resolve())
    env["XDG_CACHE_HOME"] = str((args.out / "cache").resolve())
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [sys.executable, str(REPO / "tool" / "sanitize.py"), "--folder", str(raw.resolve()),
         "--dataset", DATASET, "--whole-file"],
        env=env, check=True,
    )
    sanitized = raw.parent / (raw.name + "-sanitized")
    proc = subprocess.run(
        [sys.executable, str(REPO / "evoeval" / "evaluate.py"), "--dataset", DATASET,
         "--samples", str(sanitized.resolve())],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
    )
    (args.out / "evaluate_output.txt").write_text(proc.stdout)
    if proc.returncode != 0:
        sys.exit(f"evaluate.py failed:\n{proc.stdout[-3000:]}")

    results = json.loads((sanitized / "eval_results.json").read_text())["eval"]
    per_task = {tid: results[tid][0]["base_status"] for tid in results}
    n_pass = sum(1 for s in per_task.values() if s == "pass")
    summary = {
        "dataset": DATASET,
        "job_dir": str(args.job_dir),
        "n_tasks": len(per_task),
        "n_pass": n_pass,
        "pass@1": n_pass / len(per_task),
        "missing_answer_files": sorted(missing),
        "trial_exceptions": {tid: exc for tid, (_, exc) in trials.items() if exc},
        "per_task": dict(sorted(per_task.items(), key=lambda kv: int(kv[0].split("/")[1]))),
    }
    (args.out / "result.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{DATASET}: pass@1 = {summary['pass@1']:.4f} ({n_pass}/{len(per_task)})")


if __name__ == "__main__":
    main()
