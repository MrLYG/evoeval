"""harbor-parity: run the original side of the Harbor parity experiment.

Every step is the original's own code; this script only runs them in order:

1. data      The release file of the benchmark (evoeval/data.py URL), limited to
             the selected items, in the folder that the original's
             EVOEVAL_OVERRIDE_PATH points to. evoeval/data.py applies the
             harbor-parity fixes and exclusions when it loads the file.
2. generate  codegen/generate.py --model claude-code--<model> --greedy, one
             process per item (--id-range n n+1), --workers processes at a time.
             The HarborClaudeCodeDecoder (codegen/model.py) runs Claude Code,
             confined by Landlock; its only network is tool/harbor_parity_proxy.py
             (started here), which lets through only the model gateway.
             Runs that end with a model-API error are run again (at most
             --api-retries times), as Harbor retries such trials.
3. sanitize  tool/sanitize.py --whole-file (prompt preamble + whole solution.py).
4. evaluate  python -m evoeval.evaluate on the sanitized samples, with a new cache
             folder, so the expected outputs are computed in this run; on this
             machine, or (--evaluate-on daytona) in a 1-CPU Daytona sandbox with the
             original's evaluation image, the hardware of the Harbor verifier.

Writes <run-dir>/summary.json: pass@1 (as the original prints it, x100) and the
status of each item.

Example:
    OPENAI_API_KEY=... OPENAI_BASE_URL=... \\
    HARBOR_PARITY_CLAUDE_BIN=$HOME/.local/bin/claude \\
    python tool/harbor_parity.py --dataset EvoEval_difficult --run-dir runs/run1
"""

import argparse
import gzip
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evoeval.data import EVOEVAL_VERSION, get_dataset_metadata  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_data(dataset, run_dir, task_ids):
    url, _ = get_dataset_metadata(dataset, EVOEVAL_VERSION)
    with urllib.request.urlopen(url, timeout=120) as r:
        lines = gzip.decompress(r.read()).decode("utf-8").splitlines()
    data_dir = os.path.join(run_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    kept = []
    for line in lines:
        if not line.strip():
            continue
        if task_ids is None or json.loads(line)["task_id"] in task_ids:
            kept.append(line)
    with open(os.path.join(data_dir, dataset + ".jsonl"), "w") as f:
        f.write("\n".join(kept) + "\n")
    return data_dir


def selected_ids(dataset, data_dir):
    """Item ids after the harbor-parity exclusions (evoeval/data.py)."""
    env = dict(os.environ, EVOEVAL_OVERRIDE_PATH=data_dir, PYTHONPATH=ROOT)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from evoeval.data import get_evo_eval; "
            "print(json.dumps(list(get_evo_eval(sys.argv[1]))))",
            dataset,
        ],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        universal_newlines=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def agent_results(agent_dir):
    results = []
    if os.path.isdir(agent_dir):
        for name in sorted(os.listdir(agent_dir)):
            path = os.path.join(agent_dir, name, "result.json")
            if os.path.isfile(path):
                with open(path) as f:
                    results.append((name, json.load(f)))
    return results


def generate_one(args, run_dir, data_dir, task_id):
    number = int(task_id.split("/")[1])
    item = task_id.replace("/", "_")
    agent_dir = os.path.join(run_dir, "agent", item)
    env = dict(os.environ)
    env.update(
        EVOEVAL_OVERRIDE_PATH=data_dir,
        PYTHONPATH=ROOT,
        HARBOR_PARITY_RUN_ROOT=agent_dir,
        # One cache folder per process: evoeval/data.py creates it without exist_ok.
        XDG_CACHE_HOME=os.path.join(run_dir, "cache-generate", item),
    )
    command = [
        sys.executable,
        os.path.join(ROOT, "codegen", "generate.py"),
        "--model",
        "claude-code--" + args.model,
        "--bs",
        "1",
        "--temperature",
        "0",
        "--greedy",
        "--n_samples",
        "1",
        "--dataset",
        args.dataset,
        "--root",
        os.path.join(run_dir, "samples"),
        "--id-range",
        str(number),
        str(number + 1),
    ]
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    for attempt in range(args.api_retries + 1):
        start = time.time()
        before = {name for name, _ in agent_results(agent_dir)}
        with open(os.path.join(run_dir, "logs", f"generate-{item}-{attempt}.log"), "w") as log:
            proc = subprocess.run(
                command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        # The agent run of this attempt is the run folder that did not exist before.
        new = [result for name, result in agent_results(agent_dir) if name not in before]
        last = new[-1] if new else {"status": "no-run"}
        record = {
            "task_id": task_id,
            "attempt": attempt,
            "generate_returncode": proc.returncode,
            "seconds": round(time.time() - start, 1),
            "agent": last,
        }
        if proc.returncode == 0 and last.get("status") != "api_error":
            return record
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--task-ids", nargs="+", default=None, help="e.g. EvoEval/0")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--api-retries", type=int, default=3)
    parser.add_argument(
        "--skip-generate", action="store_true", help="only sanitize and evaluate"
    )
    parser.add_argument(
        "--evaluate-on",
        choices=["local", "daytona"],
        default="local",
        help="daytona: run the evaluator in a 1-CPU Daytona sandbox, the hardware of "
        "the Harbor verifier (needs HARBOR_PARITY_DAYTONA_PYTHON, a Python with the "
        "Daytona SDK, and DAYTONA_API_KEY)",
    )
    parser.add_argument("--label", action="append", default=[], help="Daytona sandbox label k=v")
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    os.makedirs(run_dir, exist_ok=True)
    task_ids = set(args.task_ids) if args.task_ids else None
    data_dir = write_data(args.dataset, run_dir, task_ids)
    ids = selected_ids(args.dataset, data_dir)
    model_dir = os.path.join(
        run_dir, "samples", args.dataset, "claude-code--" + args.model + "_temp_0.0"
    )

    started = time.time()
    records = []
    if not args.skip_generate:
        # The agent's only network: a proxy that lets through only the gateway.
        port = free_port()
        gateway = urlsplit(os.environ["OPENAI_BASE_URL"]).hostname
        proxy = subprocess.Popen(
            [
                sys.executable,
                os.path.join(ROOT, "tool", "harbor_parity_proxy.py"),
                "--allow",
                gateway,
                "--port",
                str(port),
                "--log",
                os.path.join(run_dir, "proxy.log"),
            ]
        )
        os.environ["HARBOR_PARITY_PROXY_PORT"] = str(port)
        time.sleep(1)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                records = list(
                    pool.map(lambda t: generate_one(args, run_dir, data_dir, t), ids)
                )
        finally:
            proxy.terminate()
            proxy.wait()
        with open(os.path.join(run_dir, "generate.json"), "w") as f:
            json.dump(records, f, indent=2)
        # Infrastructure failures are run again, never scored (as Harbor does).
        failed = [
            r["task_id"]
            for r in records
            if r["generate_returncode"] != 0 or r["agent"].get("status") in ("api_error", "no-run")
        ]
        if failed:
            raise SystemExit(
                f"{len(failed)} items ended with an infrastructure error after "
                f"{args.api_retries + 1} attempts: {failed}; run them again"
            )
    generate_seconds = round(time.time() - started, 1)

    sanitized = model_dir + "-sanitized"
    if os.path.isdir(sanitized):
        shutil.rmtree(sanitized)
    subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "tool", "sanitize.py"),
            "--folder",
            model_dir,
            "--dataset",
            args.dataset,
            "--whole-file",
        ],
        env=dict(os.environ, EVOEVAL_OVERRIDE_PATH=data_dir, PYTHONPATH=ROOT),
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )

    if args.evaluate_on == "daytona":
        # Same hardware as the Harbor verifier: a 1-CPU Daytona sandbox with the
        # original's evaluation image (tool/harbor_parity_score_daytona.py).
        results_file = os.path.join(sanitized, "eval_results.json")
        if os.path.exists(results_file):
            os.remove(results_file)
        evaluation = subprocess.run(
            [
                os.environ["HARBOR_PARITY_DAYTONA_PYTHON"],
                os.path.join(ROOT, "tool", "harbor_parity_score_daytona.py"),
                "--dataset",
                args.dataset,
                "--data-dir",
                data_dir,
                "--samples",
                sanitized,
            ]
            + [x for label in args.label for x in ("--label", label)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
    else:
        cache = os.path.join(run_dir, "cache-evaluate")
        if os.path.isdir(cache):
            shutil.rmtree(cache)
        evaluation = subprocess.run(
            [
                sys.executable,
                "-m",
                "evoeval.evaluate",
                "--dataset",
                args.dataset,
                "--samples",
                sanitized,
            ],
            env=dict(
                os.environ,
                EVOEVAL_OVERRIDE_PATH=data_dir,
                PYTHONPATH=ROOT,
                XDG_CACHE_HOME=cache,
            ),
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
    with open(os.path.join(run_dir, "evaluate.log"), "w") as f:
        f.write(evaluation.stdout)

    with open(os.path.join(sanitized, "eval_results.json")) as f:
        results = json.load(f)
    status = {tid: r[0]["base_status"] for tid, r in results["eval"].items()}
    passed = sum(s == "pass" for s in status.values())
    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "n_items": len(status),
        "n_pass": passed,
        "pass@1": round(100.0 * passed / len(status), 4),
        "generate_seconds": generate_seconds,
        "evaluate_on": args.evaluate_on,
        "status": status,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(evaluation.stdout.strip().splitlines()[-1])
    print(json.dumps({k: v for k, v in summary.items() if k != "status"}))


if __name__ == "__main__":
    main()
