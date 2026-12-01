"""Run EvoEval's tool/sanitize.py --eof on each sample separately.

tool/sanitize.py processes a whole folder and stops at the first sample it cannot handle
(for example a RecursionError on long invalid text). As in the Harbor tasks, a sample that
makes it fail is sanitized as an empty reply instead. tool/sanitize.py itself is unchanged.

  python harbor_parity/sanitize_each.py --folder <samples> --dataset EvoEval_difficult
  -> <samples>-sanitized/<Task>/0.py
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sanitize_one(task_dir: Path, dataset: str, tmp: Path) -> Path:
    folder = tmp / "samples"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.rmtree(tmp / "samples-sanitized", ignore_errors=True)
    shutil.copytree(task_dir, folder / task_dir.name)
    cmd = [sys.executable, str(REPO / "tool" / "sanitize.py"), "--folder", str(folder),
           "--dataset", dataset, "--eof"]
    if subprocess.run(cmd, capture_output=True).returncode != 0:
        print(f"sanitize.py failed on {task_dir.name}; using an empty reply")
        shutil.rmtree(tmp / "samples-sanitized", ignore_errors=True)
        (folder / task_dir.name / "0.py").write_text("")
        subprocess.run(cmd, capture_output=True, check=True)
    return tmp / "samples-sanitized" / task_dir.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, type=Path)
    ap.add_argument("--dataset", default="EvoEval_difficult")
    args = ap.parse_args()
    out = args.folder.parent / (args.folder.name + "-sanitized")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as t:
        for task_dir in sorted(p for p in args.folder.iterdir() if p.is_dir()):
            shutil.copytree(sanitize_one(task_dir, args.dataset, Path(t)), out / task_dir.name)
    print(f"Sanitized {len(list(out.iterdir()))} samples into {out}")


if __name__ == "__main__":
    main()
