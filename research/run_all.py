"""Sequential, resumable experiment driver. Never runs two models concurrently."""

import json
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT


def done(path):
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    return data.get("status") == "complete" or "records" in data or "conditions" in data


def run(arguments, log, marker=None):
    if marker and done(marker):
        print("Already completed:", " ".join(arguments), flush=True)
        return
    print("Running:", " ".join(arguments), flush=True)
    with (ROOT / "research" / log).open("w") as stream:
        result = subprocess.run([sys.executable, "-u", "-m", *arguments], cwd=ROOT,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Run failed ({result.returncode}); see research/{log}")


def main():
    root = ROOT / "research/runs"
    for seed in [11, 22, 33]:
        run(["research.practical", "train", "teacher", "--seed", str(seed)],
            f"teacher-{seed}.log", root / f"practical/teacher-{seed}/training.json")
        run(["research.practical", "distill", "--seed", str(seed)],
            f"distill-{seed}.log", root / f"practical/distilled-{seed}/distillation.json")
        run(["research.practical", "train", "student", "--seed", str(seed)],
            f"student-{seed}.log", root / f"practical/student-{seed}/training.json")
    run(["research.scratch", "smoke"], "scratch-smoke.log", root / "scratch/smoke-11/training.json")
    for seed in [11, 22, 33]:
        run(["research.scratch", "train", "--seed", str(seed)], f"scratch-{seed}.log",
            root / f"scratch/seed-{seed}/training.json")
    print("All final checkpoints trained. Beginning frozen held-out evaluations.", flush=True)
    for size in ["1.7B", "0.6B"]:
        role = "teacher" if size == "1.7B" else "student"
        run(["research.practical", "evaluate", size], f"eval-base-{size}.log",
            root / f"practical/evaluation-base-{size}.json")
        for seed in [11, 22, 33]:
            run(["research.practical", "evaluate", size, "--seed", str(seed)],
                f"eval-{role}-{seed}.log", root / f"practical/evaluation-{role}-{seed}.json")
    for seed in [11, 22, 33]:
        run(["research.scratch", "evaluate", "--seed", str(seed)], f"scratch-eval-{seed}.log",
            root / f"scratch/seed-{seed}/evaluation.json")
    for rows in [1000, 10000, 100000]:
        run(["research.storage_bench", "--rows", str(rows)], f"storage-{rows}.log",
            root / f"storage-{rows}.json")
    for size in ["1.7B", "0.6B"]:
        role = "teacher" if size == "1.7B" else "student"
        for seed in [None, 11, 22, 33]:
            name = f"base-{size}" if seed is None else f"{role}-{seed}"
            args = ["research.practical", "evaluate", size, "--variant", "citation_permutation"]
            if seed is not None:
                args += ["--seed", str(seed)]
            run(args, f"citation-{name}.log", root / f"practical/evaluation-{name}-citation_permutation.json")
    run(["research.cpu_validate"], "cpu-validate.log", root / "practical/cpu-student-11.json")
    print("Scheduled runs finished. Inspect outcome/status fields, including any incomplete CPU probe.", flush=True)


if __name__ == "__main__":
    main()
