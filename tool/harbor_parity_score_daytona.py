"""harbor-parity: run the original evaluator in a Daytona sandbox.

The evaluator's time limit is max(1 s, 4 x the reference's time), so a slow answer
can pass on a fast machine and fail on a slow one. The Harbor verifier runs in a
Daytona sandbox with 1 CPU. To score both parity sides on the same hardware, this
script runs the original command line `python -m evoeval.evaluate` in such a sandbox:
the original's evaluation image (same digest), 1 CPU, 8 GB, one sample at a time.

usage (Python with the Daytona SDK, `pip install "daytona[v0-sdk]"`, DAYTONA_API_KEY set):
    python harbor_parity_score_daytona.py --dataset EvoEval_difficult \
        --data-dir <dir with the .jsonl> --samples <sanitized samples dir> [--label k=v ...]
Writes <samples>/eval_results.json and <samples>/../evaluate-daytona.log.
"""
import argparse
import os

from daytona import Daytona
from daytona.v0 import CreateSandboxFromImageParams, Image, Resources

IMAGE = "evoeval/evoeval@sha256:47479ef7f0cc830659c99cae75cd03ba898773ca4643d54f27995bbd8d25dc7c"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def files_below(local, remote):
    for folder, _, names in os.walk(local):
        if "__pycache__" in folder:
            continue
        for name in names:
            path = os.path.join(folder, name)
            yield path, remote + "/" + os.path.relpath(path, local)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--label", action="append", default=[])
    args = parser.parse_args()
    labels = dict(x.split("=", 1) for x in args.label)

    client = Daytona().v0
    sandbox = client.create(
        CreateSandboxFromImageParams(
            image=Image.base(IMAGE).dockerfile_commands(["ENTRYPOINT []"]),
            resources=Resources(cpu=1, memory=8, disk=10),
            ephemeral=True,
            labels=labels,
        ),
        timeout=900,
    )
    try:
        uploads = list(files_below(os.path.join(ROOT, "evoeval"), "/w/fork/evoeval"))
        uploads.append((os.path.join(args.data_dir, args.dataset + ".jsonl"), f"/w/data/{args.dataset}.jsonl"))
        uploads += [
            (p, r) for p, r in files_below(args.samples, "/w/samples") if not p.endswith("eval_results.json")
        ]
        for local, remote in uploads:
            with open(local, "rb") as f:
                sandbox.fs.upload_file(f.read(), remote)
        command = (
            "cd /w && EVOEVAL_OVERRIDE_PATH=/w/data XDG_CACHE_HOME=/w/cache PYTHONPATH=/w/fork "
            f"python3 -m evoeval.evaluate --dataset {args.dataset} --samples /w/samples --parallel 1"
        )
        result = sandbox.process.exec(command, timeout=7200)
        log = os.path.join(os.path.dirname(os.path.abspath(args.samples)), "evaluate-daytona.log")
        with open(log, "w") as f:
            f.write(result.result or "")
        if result.exit_code != 0:
            raise SystemExit(f"evaluator failed with exit code {result.exit_code}; see {log}")
        data = sandbox.fs.download_file("/w/samples/eval_results.json")
        with open(os.path.join(args.samples, "eval_results.json"), "wb") as f:
            f.write(data)
        print((result.result or "").strip().splitlines()[-1])
    finally:
        client.delete(sandbox)


if __name__ == "__main__":
    main()
