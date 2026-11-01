"""Copy completed runs into an inspectable, hash-checked public artifact package."""

import json
from pathlib import Path
import re
import shutil

from .common import ROOT, digest, write_json


def public_text(text):
    return text.replace(str(ROOT), "${PROJECT_ROOT}")


def main():
    source = ROOT / "research/runs"
    destination = ROOT / "research/artifacts"
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        if path.parent.name.startswith("smoke-"):
            continue
        if name.endswith(".safetensors") and name not in {"adapters.safetensors", "reader.safetensors"}:
            continue  # Final checkpoints only; do not ship duplicate intermediate adapters.
        if path.suffix not in {".json", ".jsonl", ".safetensors"}:
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in {".json", ".jsonl"}:
            target.write_text(public_text(path.read_text()))
        else:
            shutil.copy2(path, target)
        copied.append(target)
    # Keep full stdout for the callback-logging deviation and resource inspection.
    logs = destination / "logs"
    logs.mkdir(exist_ok=True)
    for path in (ROOT / "research").glob("*.log"):
        if path.stem in {"plot-install", "run-all"}:
            continue
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", path.read_text(errors="replace"))
        text = "\n".join(line.rstrip() for line in text.splitlines()) + ("\n" if text else "")
        target = logs / (path.stem + ".txt")
        target.write_text(public_text(text))
        copied.append(target)
    sample = ROOT / "research/work/cpu-sample.txt"
    if sample.exists():
        lines = [line.rstrip() for line in sample.read_text().splitlines()
                 if any(term in line for term in ["Date/Time:", "Launch Time:", "Physical footprint", "QuantizedMatmul::eval_cpu"])]
        target = logs / "cpu-native-sample-excerpt.txt"
        target.write_text(public_text("\n".join(lines) + "\n"))
        copied.append(target)
    # The original local prototype's report paths are made portable for publishing.
    for name in ["baseline.json", "evidence-evaluation.json"]:
        path = ROOT / "reports" / name
        private = ROOT / "research/work/original-reports" / name
        private.parent.mkdir(parents=True, exist_ok=True)
        if not private.exists():
            shutil.copy2(path, private)
        path.write_text(public_text(path.read_text()))
    for name in ["baseline.server", "baseline.llama-bench", "evidence-evaluation.server"]:
        path = ROOT / "reports" / f"{name}.log"
        if path.exists():
            (ROOT / "reports" / f"{name}.txt").write_text(public_text(path.read_text()))
    manifest = {"version": 1, "path_redaction": "Absolute checkout paths replaced with ${PROJECT_ROOT}; stdout ANSI escapes and trailing whitespace removed. Numeric results and output content are unchanged.",
                "files": {str(path.relative_to(ROOT)): {"sha256": digest(path), "bytes": path.stat().st_size} for path in sorted(copied)}}
    write_json(destination / "manifest.json", manifest)
    print(f"Packaged {len(copied)} files, {sum(path.stat().st_size for path in copied) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
