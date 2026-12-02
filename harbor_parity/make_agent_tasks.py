"""Original side of the Harbor parity runs: put a CLI agent in place of the model call.

For each EvoEval item, write a folder that `harbor run` can start: the agent gets the
original's chat prompt for API models (codegen/model.py, OpenAIChatDecoder.generation_template,
filled with prompt.strip()) plus one line that says where the answer goes, in the same image
as the Harbor tasks. Harbor only runs the agent and collects /workspace/solution.py; scoring
happens afterwards with the original's own steps (collect_and_score.py).

Usage:
    python harbor_parity/prepare_data.py --out harbor_parity/data
    python harbor_parity/make_agent_tasks.py --data-dir harbor_parity/data --out <tasks dir>
"""

import argparse
import ast
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET = "EvoEval_difficult"
ANSWER_LINE = "Write the completed code to `/workspace/solution.py`."

DOCKERFILE = """\
# Python 3.9, the version of the original's evaluation image (evoeval/evoeval).
FROM python:3.9-slim-bookworm@sha256:a02e9c5406c416c504d6c9a1a306ff4080c3173f1008d192f953bd20382a2d5c

WORKDIR /workspace
"""

TASK_TOML = """\
version = "1.0"
artifacts = ["/workspace/solution.py"]

[task]
name = "evo-eval/original-side__{tid}"

[agent]
timeout_sec = 1800.0
network_mode = "no-network"

[verifier]
timeout_sec = 600.0

[environment]
build_timeout_sec = 900.0
cpus = 1
memory_mb = 4096
storage_mb = 10240
"""

TEST_SH = """\
#!/bin/bash
# Not used: run with --disable-verification. The answers are scored on the host with the
# original's tool/sanitize.py and evoeval/evaluate.py (harbor_parity/collect_and_score.py).
echo "Score with harbor_parity/collect_and_score.py" >&2
exit 1
"""


def original_chat_template() -> str:
    """Read OpenAIChatDecoder.generation_template from codegen/model.py without importing it."""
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


def local_task_id(task_id: str) -> str:
    return f"difficult-{int(task_id.split('/')[1])}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task-ids", nargs="+", default=None, help="e.g. difficult-0 difficult-5")
    args = ap.parse_args()

    template = original_chat_template()
    items = [json.loads(line) for line in (args.data_dir / f"{DATASET}.jsonl").read_text().splitlines() if line.strip()]
    if args.out.exists():
        shutil.rmtree(args.out)
    n = 0
    for item in items:
        tid = local_task_id(item["task_id"])
        if args.task_ids and tid not in args.task_ids:
            continue
        d = args.out / tid
        (d / "environment").mkdir(parents=True)
        (d / "tests").mkdir()
        (d / "instruction.md").write_text(
            template.format(prompt=item["prompt"].strip()) + "\n\n" + ANSWER_LINE + "\n"
        )
        (d / "task.toml").write_text(TASK_TOML.format(tid=tid))
        (d / "environment" / "Dockerfile").write_text(DOCKERFILE)
        (d / "tests" / "test.sh").write_text(TEST_SH)
        (d / "tests" / "test.sh").chmod(0o755)
        n += 1
    print(f"Wrote {n} agent task folders to {args.out}")


if __name__ == "__main__":
    main()
