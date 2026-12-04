"""Shared pieces of the Harbor parity runner (original side).

This fork adds one layer to EvoEval: a command-line agent (run through Harbor in a
sandbox) takes the place of the model call of ``codegen/generate.py``. Everything
else is the original: the data loader (``evoeval.data``), the prompt template
(``codegen/model.py``), and the evaluator (``evoeval/evaluate.py``).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = "EvoEval_difficult"
ANSWER_PATH = "/workspace/solution.py"
# The only sentence added to the original prompt: where the answer goes.
ANSWER_LINE = f"Write your completed code to `{ANSWER_PATH}`."

# Items whose reference the authors confirm is wrong (issue #2); no source gives
# a correct reference, so they are excluded on both parity sides.
EXCLUDED_ITEMS = ("EvoEval/32", "EvoEval/73")
# Straightforward fix confirmed by the authors in issue #2 ("Agreed that we should
# count all whitespace here"), applied on both parity sides.
REFERENCE_FIXES = {
    "EvoEval/23": (
        "string = string.replace(' ', '')",
        "string = ''.join(ch for ch in string if not ch.isspace())",
    ),
}


def generation_template() -> str:
    """Read ``OpenAIChatDecoder.generation_template`` from codegen/model.py.

    Parsed with ``ast`` so that the heavy imports of model.py (torch, vllm, ...)
    are not needed.
    """
    tree = ast.parse((REPO_ROOT / "codegen" / "model.py").read_text())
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


def render_instruction(prompt: str) -> str:
    """User message of OpenAIChatDecoder.codegen (model.py:835) + the answer line."""
    message = generation_template().format(prompt=prompt.strip())
    return f"{message}\n\n{ANSWER_LINE}\n"


def load_problems() -> Dict[str, dict]:
    """Problems of the parity set: the original loader, then the fixes of issue #2."""
    from evoeval.data import get_evo_eval

    problems = get_evo_eval(DATASET)
    out = {}
    for task_id, problem in problems.items():
        if task_id in EXCLUDED_ITEMS:
            continue
        problem = dict(problem)
        if task_id in REFERENCE_FIXES:
            old, new = REFERENCE_FIXES[task_id]
            sol = problem["canonical_solution"]
            if old in sol:  # release data; the override file is already fixed
                assert sol.count(old) == 1, task_id
                problem["canonical_solution"] = sol.replace(old, new)
            else:
                assert new in sol, task_id
        out[task_id] = problem
    return out


def write_dataset_override(out_dir: Path, ids=None) -> Path:
    """Write the patched dataset where ``EVOEVAL_OVERRIDE_PATH`` points."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{DATASET}.jsonl"
    with open(path, "w") as f:
        for task_id, problem in load_problems().items():
            if ids is None or task_id in ids:
                f.write(json.dumps(problem) + "\n")
    return path


def split_future_imports(code: str):
    """Return (head, rest): head holds the file's leading docstring and
    ``from __future__`` imports when the file has such imports, else ""."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "", code
    end = 0
    for i, node in enumerate(tree.body):
        if (
            i == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            end = node.end_lineno or node.lineno
            continue
        break
    if end == 0:
        return "", code
    lines = code.splitlines(keepends=True)
    head = "".join(lines[:end])
    if not head.endswith("\n"):
        head += "\n"
    return head, "".join(lines[end:])


def file_sanitize(prompt: str, entry_point: str, code: str) -> str:
    """``tool/sanitize.py`` converted for an answer file.

    The original step cuts the target function out of a chat reply and puts the
    prompt's text before ``def <entry_point>(`` (imports, given helpers) in front
    of it. For a file answer only the second part still applies: the prompt's text
    goes in front of the whole file (after leading ``from __future__`` imports).
    The cutting only served chat replies and is left out.
    """
    def_left = "def " + entry_point + "("
    prefix = prompt.split(def_left)[0]
    head, rest = split_future_imports(code)
    return head + prefix + rest


def ensure_env() -> None:
    os.environ.setdefault("PYTHONPATH", str(REPO_ROOT))
