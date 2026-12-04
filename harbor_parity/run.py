"""Original-side parity runner: a Harbor agent in place of the model call.

Pipeline (one run):

  prepare   patched dataset file for EVOEVAL_OVERRIDE_PATH + one Harbor task per
            item whose instruction.md is the original prompt (OpenAIChatDecoder
            template) plus the answer-file line
  (harbor)  harbor run -p <out>/tasks -a codex ... --disable-verification
            (the agent's /workspace/solution.py is downloaded as an artifact)
  collect   raw answers -> <samples>/<item>/0.py, the layout of codegen/generate.py
  sanitize  converted tool/sanitize.py -> <samples>-sanitized
  evaluate  original evoeval/evaluate.py, unchanged, on the sanitized folder

Run ``prepare`` without EVOEVAL_OVERRIDE_PATH (it reads the v0.1.0 release).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harbor_parity.common import (  # noqa: E402
    DATASET,
    REPO_ROOT,
    file_sanitize,
    render_instruction,
    write_dataset_override,
)

TEMPLATE = Path(__file__).parent / "agent_task_template"


def task_dir_name(task_id: str) -> str:
    return f"difficult-{task_id.split('/')[1]}"


def read_data(data_dir) -> dict:
    path = Path(data_dir) / f"{DATASET}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["task_id"]: r for r in rows}


def cmd_prepare(args) -> None:
    out = Path(args.out)
    if os.environ.get("EVOEVAL_OVERRIDE_PATH"):
        sys.exit("Unset EVOEVAL_OVERRIDE_PATH for prepare (it reads the release data).")
    ids = None if not args.ids else {f"EvoEval/{i}" for i in args.ids}
    data_path = write_dataset_override(out / "data", ids)
    problems = read_data(out / "data")
    tasks = out / "tasks"
    if tasks.exists():
        shutil.rmtree(tasks)
    for task_id, problem in problems.items():
        d = tasks / task_dir_name(task_id)
        shutil.copytree(TEMPLATE, d)
        toml = (d / "task.toml").read_text().replace(
            "{task_name}", f"evoeval-original/{task_dir_name(task_id)}"
        )
        (d / "task.toml").write_text(toml)
        (d / "instruction.md").write_text(render_instruction(problem["prompt"]))
    print(f"{len(problems)} tasks in {tasks}; dataset override {data_path}")


def cmd_collect(args) -> None:
    job = Path(args.job)
    samples = Path(args.samples)
    if samples.exists():
        shutil.rmtree(samples)
    problems = read_data(args.data)
    by_task = {}
    for trial in sorted(job.iterdir()):
        cfg = trial / "config.json"
        if not trial.is_dir() or not cfg.is_file():
            continue
        task_path = json.loads(cfg.read_text())["task"]["path"]
        name = Path(task_path).name
        result = trial / "result.json"
        exc = None
        if result.is_file():
            exc = (json.loads(result.read_text()).get("exception_info") or {}).get(
                "exception_type"
            )
        by_task.setdefault(name, []).append((trial, exc))
    missing, errors = [], []
    for task_id in problems:
        name = task_dir_name(task_id)
        trials = by_task.get(name, [])
        if not trials:
            missing.append(task_id)
            continue
        trial, exc = trials[-1]
        if exc and exc not in ("AgentTimeoutError",):
            errors.append((task_id, exc))
        answer = trial / "artifacts" / "workspace" / "solution.py"
        out = samples / task_id.replace("/", "_") / "0.py"
        out.parent.mkdir(parents=True, exist_ok=True)
        # No answer file = no usable answer: an empty sample (the evaluator fails it).
        out.write_bytes(answer.read_bytes() if answer.is_file() else b"")
    print(f"collected {len(problems) - len(missing)} answers into {samples}")
    if missing:
        sys.exit(f"missing trials for: {missing}")
    if errors:
        print(f"WARNING trials with infrastructure exceptions: {errors}")


def cmd_sanitize(args) -> None:
    folder = Path(args.folder)
    new_folder = folder.parent / (folder.name + "-sanitized")
    if new_folder.exists():
        shutil.rmtree(new_folder)
    problems = read_data(args.data)
    n = 0
    for pyf in sorted(folder.rglob("*.py")):
        task_id = pyf.parent.name.replace("_", "/")
        p = problems[task_id]
        code = pyf.read_bytes().decode("utf-8", errors="replace")
        new = new_folder / pyf.relative_to(folder)
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_text(file_sanitize(p["prompt"], p["entry_point"], code), encoding="utf-8")
        n += 1
    print(f"sanitized {n} files into {new_folder}")


def cmd_evaluate(args) -> None:
    env = dict(os.environ)
    env["EVOEVAL_OVERRIDE_PATH"] = str(Path(args.data).resolve())
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, str(REPO_ROOT / "evoeval" / "evaluate.py"),
           "--dataset", DATASET, "--samples", str(Path(args.samples).resolve())]
    if args.i_just_wanna_run:
        cmd.append("--i-just-wanna-run")
    subprocess.run(cmd, env=env, check=True)
    res = json.loads((Path(args.samples) / "eval_results.json").read_text())
    passed = sum(r[0]["base_status"] == "pass" for r in res["eval"].values())
    print(f"{DATASET}: {passed}/{len(res['eval'])} pass@1 = {100 * passed / len(res['eval']):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--out", required=True)
    p.add_argument("--ids", nargs="*", help="item numbers (default: all 98)")
    p = sub.add_parser("collect"); p.add_argument("--job", required=True); p.add_argument("--samples", required=True)
    p.add_argument("--data", required=True)
    p = sub.add_parser("sanitize"); p.add_argument("--folder", required=True); p.add_argument("--data", required=True)
    p = sub.add_parser("evaluate"); p.add_argument("--data", required=True); p.add_argument("--samples", required=True)
    p.add_argument("--i-just-wanna-run", action="store_true")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "collect": cmd_collect, "sanitize": cmd_sanitize,
     "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
