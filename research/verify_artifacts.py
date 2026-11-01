"""Standard-library integrity check suitable for CPU-only CI."""

import hashlib
import json
from pathlib import Path

from .common import ROOT


def main():
    manifest_path = ROOT / "research/artifacts/manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("Public artifact manifest is missing")
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(relative)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Artifact checksum/size mismatch: {relative}")
    print(f"Verified {len(manifest['files'])} published artifacts")


if __name__ == "__main__":
    main()
