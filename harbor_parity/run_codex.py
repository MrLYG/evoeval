"""Run a command-line agent (Codex CLI through Harbor) as the "model" of EvoEval.

EvoEval's published results come from `codegen/generate.py`: one call per problem to a
decoder of `codegen/model.py`, whose reply is written as `<root>/<dataset>/<model>/<Task_N>/0.py`,
then `tool/sanitize.py` and `evoeval/evaluate.py` score it. This script replaces only the
decoder call: the agent gets the text that the chat decoders send (the template of
`OpenAIChatDecoder`, read from `codegen/model.py`, filled with `prompt.strip()`), plus one
sentence that says where to save the code, works in a sandbox, and its file
`/workspace/solution.py` becomes the reply. Loading, sanitizing and scoring stay the
original's.

Steps (see harbor_parity/README.md):
  prepare  - write one Harbor task per problem (instruction + agent image, no tests)
  (harbor run -p <tasks> -a codex ... --disable-verification)
  collect  - write each agent's solution.py into the folder layout of generate.py
"""

import argparse
import ast
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from evoeval.data import get_evo_eval  # noqa: E402  (the original loader)

# The one sentence that an agent in a sandbox needs and the original prompt does not have.
ANSWER_SENTENCE = "Save the completed code in `/workspace/solution.py`."
ANSWER_PATH = "/workspace/solution.py"

TASK_TOML = """version = "1.0"
artifacts = ["{answer}"]

[task]
name = "evoeval-original/{slug}"

[agent]
timeout_sec = 900.0
network_mode = "no-network"

[environment]
build_timeout_sec = 1200.0
cpus = 1
memory_mb = 4096
storage_mb = 10240
"""

# Trial errors that are the agent's own result: Harbor scores these trials (its error
# policy: should_grade and has_valid_reward), so here the file, or no file, is the reply.
AGENT_OUTCOMES = {
    "NonZeroAgentExitCodeError",
    "AgentTimeoutError",
    "ContextWindowExceededError",
    "OutputTokenExceededError",
    "ContextLengthExceededError",
    "OutputLengthExceededError",
    "AgentSafetyRefusalError",
    "ContentPolicyViolationError",
}

PLACEHOLDER_TEST = """#!/bin/bash
# Not used: run with --disable-verification. Scoring is evoeval/evaluate.py.
exit 1
"""


def generation_template() -> str:
    """OpenAIChatDecoder.generation_template from codegen/model.py, without importing it
    (model.py imports torch, vllm and the provider SDKs)."""
    tree = ast.parse((REPO / "codegen" / "model.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "OpenAIChatDecoder":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and getattr(stmt.targets[0], "id", None) == "generation_template"
                ):
                    return ast.literal_eval(stmt.value)
    raise RuntimeError("generation_template not found in codegen/model.py")


def construct_prompt(task: dict) -> str:
    # codegen/generate.py: construct_contract_prompt(task["prompt"], "no", ...) returns
    # task["prompt"]; the chat decoders then format the template with prompt.strip().
    message = generation_template().format(prompt=task["prompt"].strip())
    return message + "\n\n" + ANSWER_SENTENCE + "\n"


def slug(task_id: str) -> str:
    return task_id.replace("/", "_")


def prepare(args) -> None:
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    dockerfile = (Path(__file__).parent / "environment" / "Dockerfile").read_text()
    problems = get_evo_eval(args.dataset)
    for task_id, task in problems.items():
        d = out / slug(task_id)
        (d / "environment").mkdir(parents=True)
        (d / "tests").mkdir()
        (d / "instruction.md").write_text(construct_prompt(task))
        (d / "environment" / "Dockerfile").write_text(dockerfile)
        (d / "task.toml").write_text(TASK_TOML.format(answer=ANSWER_PATH, slug=slug(task_id).lower()))
        (d / "tests" / "test.sh").write_text(PLACEHOLDER_TEST)
        os.chmod(d / "tests" / "test.sh", 0o755)
    print(f"Wrote {len(problems)} agent tasks to {out}")


def collect(args) -> None:
    """Write each trial's /workspace/solution.py as the reply text, like generate.py does
    for conversational models (`f.write(impl)`). No file -> empty reply."""
    problems = get_evo_eval(args.dataset)
    job = Path(args.job)
    workdir = Path(args.workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    replies, trials, outcomes = {}, {}, {}
    for trial_dir in sorted(p for p in job.iterdir() if p.is_dir()):
        config = trial_dir / "config.json"
        if not config.is_file():
            continue
        task_name = Path(json.loads(config.read_text())["task"]["path"]).name
        answer = trial_dir / "artifacts" / ANSWER_PATH.lstrip("/")
        result = json.loads((trial_dir / "result.json").read_text())
        exc = (result.get("exception_info") or {}).get("exception_type")
        if exc and exc not in AGENT_OUTCOMES:
            # Harbor reruns these on its side too (no valid reward): infrastructure or API.
            raise SystemExit(
                f"{trial_dir.name}: trial failed outside the agent ({exc}); "
                f"rerun it: harbor job resume -p {job} -f {exc}"
            )
        outcomes[exc or "none"] = outcomes.get(exc or "none", 0) + 1
        if task_name in trials:
            raise SystemExit(f"Two trials for {task_name}: {trials[task_name]}, {trial_dir.name}")
        trials[task_name] = trial_dir.name
        # As in the Harbor tasks: a missing file or one that is not UTF-8 text is an empty reply.
        try:
            replies[task_name] = answer.read_bytes().decode("utf-8") if answer.is_file() else ""
        except UnicodeDecodeError:
            replies[task_name] = ""
    missing = [t for t in problems if slug(t) not in replies]
    if missing:
        raise SystemExit(f"No trial for {len(missing)} problems, e.g. {missing[:5]}")
    for task_id in problems:
        d = workdir / slug(task_id)
        d.mkdir(parents=True)
        (d / "0.py").write_text(replies[slug(task_id)], encoding="utf-8")
    empty = sum(1 for t in problems if not replies[slug(t)])
    print(f"Wrote {len(problems)} samples to {workdir} ({empty} empty replies)")
    print(f"Trial outcomes: {json.dumps(outcomes, sort_keys=True)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dataset", default="EvoEval_difficult")
    p.add_argument("--out", required=True, help="folder for the agent tasks")
    c = sub.add_parser("collect")
    c.add_argument("--dataset", default="EvoEval_difficult")
    c.add_argument("--job", required=True, help="Harbor job folder of the agent run")
    c.add_argument("--workdir", required=True, help="<root>/<dataset>/<model>_temp_x folder to write")
    args = ap.parse_args()
    {"prepare": prepare, "collect": collect}[args.cmd](args)


if __name__ == "__main__":
    main()
