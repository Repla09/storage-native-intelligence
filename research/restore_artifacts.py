"""Restore published final runs for evaluation without retraining or overwriting work."""

import json
from pathlib import Path
import shutil

from .common import ROOT, digest
from .verify_artifacts import main as verify


def main():
    verify()
    artifacts = ROOT / "research/artifacts"
    manifest = json.loads((artifacts / "manifest.json").read_text())
    count = 0
    for relative in manifest["files"]:
        source = ROOT / relative
        path = source.relative_to(artifacts)
        if path.parts[0] == "logs":
            continue
        destination = ROOT / "research/runs" / path
        if destination.exists():
            if digest(destination) != digest(source):
                raise FileExistsError(f"Existing run differs; move it before restoring: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        count += 1
    print(f"Restored {count} files into research/runs")


if __name__ == "__main__":
    main()
