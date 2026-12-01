"""Score a folder of EvoEval samples in EvoEval's own image, on a Daytona sandbox.

This is EvoEval's documented evaluation (``docker run evoeval/evoeval ...``) on a cloud
sandbox, preceded by EvoEval's post-processing of replies:

    python3 /evoeval/tool/sanitize.py --folder <samples> --dataset <dataset> --eof
    python3 harbor/isolated_evaluate.py --dataset <dataset> --samples <samples>-sanitized

``isolated_evaluate.py`` runs ``evoeval.evaluate`` unchanged except that the tested code
runs without access to the expected outputs (see that file). The data is downloaded by
EvoEval itself (``evoeval.data``, release v0.1.0). The sandbox runs as root, like
``docker run``, and is deleted at the end.

With Docker instead of Daytona, the same commands are:

    docker run --rm -v $PWD:/app --entrypoint bash \
      evoeval/evoeval@sha256:47479ef7f0cc830659c99cae75cd03ba898773ca4643d54f27995bbd8d25dc7c \
      -c "python3 /evoeval/tool/sanitize.py --folder /app/<samples> --dataset <dataset> --eof && \
          python3 /app/harbor/isolated_evaluate.py --dataset <dataset> --samples /app/<samples>-sanitized"

Usage:
    python harbor/score_in_image.py --dataset EvoEval_difficult --samples <root>/<dataset>/<run>
"""

import argparse
import io
import json
import os
import re
import shlex
import tarfile
import time
from pathlib import Path

from daytona import CreateSandboxFromImageParams, Daytona, Image, Resources

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="EvoEval_difficult")
    p.add_argument("--samples", required=True, help="EvoEval sample folder (<task>/0.py)")
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--memory-gb", type=int, default=8)
    p.add_argument(
        "--parallel",
        type=int,
        default=None,
        help="evaluate.py --parallel (default: half of --cpus, the default of evaluate.py "
        "on a machine whose cpu_count() is its own; in a sandbox cpu_count() reports "
        "the host's CPUs)",
    )
    p.add_argument("--label", action="append", default=[], help="key=value sandbox label")
    args = p.parse_args()

    samples = Path(args.samples).resolve()
    parallel = args.parallel or max(1, args.cpus // 2)
    run = samples.name
    for bad in ("chatgpt", "mistral", "incoder", "polycoder"):
        # sanitize.py changes its rules when these appear in the folder name
        assert bad not in str(samples), f"folder name must not contain {bad!r}"

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(samples, arcname=run)
        tar.add(HERE / "isolated_evaluate.py", arcname="isolated_evaluate.py")
    labels = dict(kv.split("=", 1) for kv in args.label)

    daytona = Daytona()
    sandbox = daytona.create(
        CreateSandboxFromImageParams(
            image=Image.from_dockerfile(HERE / "scoring.Dockerfile"),
            resources=Resources(cpu=args.cpus, memory=args.memory_gb, disk=10),
            labels=labels or None,
            ephemeral=True,
        ),
        timeout=1800,
        on_snapshot_create_logs=lambda line: None,
    )
    try:
        sandbox.fs.upload_file(buf.getvalue(), "/root/upload.tar.gz")
        d = shlex.quote(args.dataset)
        script = f"""
set -u
mkdir -p /root/work && chmod 700 /root/work && cd /root/work
tar xzf /root/upload.tar.gz
python3 /evoeval/tool/sanitize.py --folder /root/work/{run} --dataset {d} --eof > sanitize.log 2>&1 || {{ cat sanitize.log; exit 3; }}
echo "cpu_count=$(python3 -c 'import multiprocessing as m; print(m.cpu_count())') nproc=$(nproc) parallel={parallel}" > env.log
python3 /root/work/isolated_evaluate.py --dataset {d} --samples /root/work/{run}-sanitized --parallel {parallel} > evaluate.log 2>&1
status=$?
python3 -c "import os; os.setgid(65534); os.setuid(65534); os.kill(-1, 9)" >/dev/null 2>&1 || true
exit $status
"""
        sandbox.fs.upload_file(script.encode(), "/root/score.sh")
        t0 = time.time()
        res = sandbox.process.exec("bash /root/score.sh", timeout=7200)
        print(f"scoring took {time.time() - t0:.0f}s, exit {res.exit_code}")
        out_dir = samples.parent / f"{run}-sanitized"
        out_dir.mkdir(exist_ok=True)
        for name in ("env.log", "sanitize.log", "evaluate.log"):
            data = sandbox.fs.download_file(f"/root/work/{name}")
            (out_dir / name).write_bytes(data or b"")
        if res.exit_code != 0:
            print((out_dir / "sanitize.log").read_text()[-3000:])
            print((out_dir / "evaluate.log").read_text()[-3000:])
            raise SystemExit(f"scoring failed with exit {res.exit_code}")
        results = sandbox.fs.download_file(f"/root/work/{run}-sanitized/eval_results.json")
        (out_dir / "eval_results.json").write_bytes(results)
        tar_out = sandbox.process.exec(
            f"cd /root/work && tar czf /root/sanitized.tar.gz {run}-sanitized", timeout=600
        )
        if tar_out.exit_code == 0:
            (out_dir.parent / f"{run}-sanitized.tar.gz").write_bytes(
                sandbox.fs.download_file("/root/sanitized.tar.gz")
            )
    finally:
        daytona.delete(sandbox)

    log = re.sub(r"\x1b\[[0-9;]*m", "", (out_dir / "evaluate.log").read_text())
    printed = re.findall(r"pass@1:\s*([0-9.]+)", log)
    evals = json.loads((out_dir / "eval_results.json").read_text())["eval"]
    passed = sum(r[0]["base_status"] == "pass" for r in evals.values())
    summary = {
        "dataset": args.dataset,
        "run": run,
        "n_problems": len(evals),
        "n_pass": passed,
        "pass@1": passed / len(evals),
        "printed_pass@1": float(printed[-1]) if printed else None,
        "status": {k: v[0]["base_status"] for k, v in sorted(evals.items())},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{args.dataset} {run}: pass@1 = {summary['pass@1']:.3f} ({passed}/{len(evals)})")


if __name__ == "__main__":
    main()
