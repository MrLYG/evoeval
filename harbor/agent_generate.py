"""EvoEval code generation with a Harbor agent in place of the model call.

This is ``codegen/generate.py`` for parity with the Harbor adapter: the problems come
from ``evoeval.data.get_evo_eval``, the message is the one ``codegen/model.py`` sends
to API models (``OpenAIChatDecoder.generation_template`` filled with
``prompt.strip()``), and only the model call changes. A Harbor agent (for example
codex) gets the message plus one line that says where to save the answer, works in a
sandbox of ``harbor/agent-env/Dockerfile`` with no network except its model endpoint,
and writes ``/workspace/solution.py``. That file is stored where ``generate.py``
stores a reply (``<root>/<dataset>/<run>/EvoEval_<n>/0.py``), so EvoEval's own
``tool/sanitize.py`` and ``evoeval/evaluate.py`` score it unchanged
(``harbor/score_in_image.py``).

Two steps:

    # 1. write one minimal Harbor task per problem and run the agent on them
    python harbor/agent_generate.py run --dataset EvoEval_difficult --work <dir> \
        --job-name <run> -- -a codex -m openai/deepseek-v4.1-flash --ak version=0.172.0 \
        -e daytona -n 14

    # 2. copy the agents' answers into EvoEval's sample folder layout
    python harbor/agent_generate.py collect --dataset EvoEval_difficult --work <dir> \
        --job-name <run> --root <samples root>
"""

import argparse
import ast
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from evoeval.data import get_evo_eval  # noqa: E402

ANSWER_PATH = "/workspace/solution.py"
# The one sentence added to EvoEval's message: an agent hands its answer over as a file.
ANSWER_LINE = f"Save the completed code to `{ANSWER_PATH}`."
AGENT_TIMEOUT_SEC = 1800.0  # EvoEval itself has no agent; generous limit
# Trial errors that end the agent but leave a valid result: the answer file (or its
# absence) is scored, as Harbor does (harbor/models/trial/error_policy.py, the group with
# should_grade=True and has_valid_reward=True). Other errors broke outside the agent: run
# those trials again with `harbor job resume -f <ErrorType>`.
AGENT_ERRORS_SCORED = {
    "NonZeroAgentExitCodeError",
    "AgentTimeoutError",
    "ContextWindowExceededError",
    "OutputTokenExceededError",
    "ContextLengthExceededError",
    "OutputLengthExceededError",
    "AgentSafetyRefusalError",
    "ContentPolicyViolationError",
}


def original_template() -> str:
    """OpenAIChatDecoder.generation_template from codegen/model.py (no torch import)."""
    tree = ast.parse((REPO / "codegen" / "model.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "OpenAIChatDecoder":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "generation_template"
                ):
                    return ast.literal_eval(stmt.value)
    raise RuntimeError("OpenAIChatDecoder.generation_template not found")


def build_message(prompt: str) -> str:
    # codegen/model.py OpenAIChatDecoder.codegen: generation_template.format(prompt=prompt.strip())
    return original_template().format(prompt=prompt.strip()) + "\n\n" + ANSWER_LINE + "\n"


def task_dir_name(task_id: str) -> str:
    return task_id.replace("/", "_")  # EvoEval/7 -> EvoEval_7, as generate.py names folders


TASK_TOML = """version = "1.0"
artifacts = ["{answer}"]

[task]
name = "evoeval-original-side/{name}"

[agent]
timeout_sec = {timeout}
network_mode = "no-network"

[verifier]
timeout_sec = 60.0

[environment]
build_timeout_sec = 600.0
cpus = 1
memory_mb = 4096
storage_mb = 10240
"""


def write_tasks(dataset: str, tasks_dir: Path) -> int:
    problems = get_evo_eval(dataset)
    if tasks_dir.exists():
        shutil.rmtree(tasks_dir)
    for task_id, problem in problems.items():
        d = tasks_dir / task_dir_name(task_id)
        (d / "environment").mkdir(parents=True)
        (d / "tests").mkdir()
        (d / "task.toml").write_text(
            TASK_TOML.format(
                answer=ANSWER_PATH, name=task_dir_name(task_id), timeout=AGENT_TIMEOUT_SEC
            )
        )
        (d / "instruction.md").write_text(build_message(problem["prompt"]))
        shutil.copy(REPO / "harbor" / "agent-env" / "Dockerfile", d / "environment")
        # Not used: the agent runs with --disable-verification, EvoEval scores later.
        (d / "tests" / "test.sh").write_text(
            "#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"
        )
        (d / "tests" / "test.sh").chmod(0o755)
    return len(problems)


def cmd_run(args, harbor_args):
    work = Path(args.work).resolve()
    # one task folder per job, so that runs can go at the same time
    tasks_dir = work / "tasks" / args.job_name / args.dataset
    n = write_tasks(args.dataset, tasks_dir)
    print(f"Wrote {n} tasks to {tasks_dir}")
    cmd = shlex.split(args.harbor) + [
        "run",
        "-p",
        str(tasks_dir),
        "-o",
        str(work / "jobs"),
        "--job-name",
        args.job_name,
        "--disable-verification",
        "-y",
    ] + harbor_args
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    sys.exit(subprocess.call(cmd))


def cmd_collect(args):
    work = Path(args.work).resolve()
    job = work / "jobs" / args.job_name
    problems = get_evo_eval(args.dataset)
    out = Path(args.root).resolve() / args.dataset / args.job_name
    if out.exists():
        shutil.rmtree(out)

    found, errors, empty = {}, [], []
    for trial in sorted(p for p in job.iterdir() if (p / "result.json").is_file()):
        result = json.loads((trial / "result.json").read_text())
        name = result["task_name"].split("/")[-1]
        exc = (result.get("exception_info") or {}).get("exception_type")
        if exc and exc not in AGENT_ERRORS_SCORED:
            errors.append(f"{name}: {exc}")
            continue
        found[name] = trial / "artifacts" / ANSWER_PATH.lstrip("/")

    missing = [task_dir_name(t) for t in problems if task_dir_name(t) not in found]
    if errors or missing:
        print("Trials that broke outside the agent (run them again):", *errors, sep="\n  ")
        print("Problems without a finished trial:", missing)
        if not args.allow_incomplete:
            sys.exit(1)

    for task_id in problems:
        name = task_dir_name(task_id)
        if name not in found:
            # evaluate.py needs a sample for every problem; with --allow-incomplete
            # (a run on a subset) the others get an empty sample and are not counted.
            dst = out / name / "0.py"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("", encoding="utf-8")
            continue
        dst = out / name / "0.py"
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = found[name]
        text = ""
        if src.is_file():
            try:
                text = src.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                text = ""  # unusable answer: scored like an empty reply
        if not text:
            empty.append(name)
        dst.write_text(text, encoding="utf-8")
    (out.parent / f"{args.job_name}.trials.json").write_text(
        json.dumps({"run_tasks": sorted(found), "empty_answers": empty}, indent=2)
    )
    print(f"Wrote {len(found)} samples to {out}; empty or missing answers: {empty}")


def main():
    argv = sys.argv[1:]
    harbor_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, harbor_args = argv[:i], argv[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    c = sub.add_parser("collect")
    for s in (r, c):
        s.add_argument("--dataset", default="EvoEval_difficult")
        s.add_argument("--work", required=True, help="folder for tasks and Harbor jobs")
        s.add_argument("--job-name", required=True)
    r.add_argument("--harbor", default="harbor", help="command that runs the Harbor CLI")
    c.add_argument("--root", required=True, help="root of EvoEval sample folders")
    c.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args, harbor_args)
    else:
        cmd_collect(args)


if __name__ == "__main__":
    main()
