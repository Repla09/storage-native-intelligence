"""Explicit, checksum-verified setup. Inference never calls this module implicitly."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
LOCK = json.loads(Path(__file__).with_name("assets.lock.json").read_text())
DEFAULT_MODEL = ROOT / "models" / LOCK["model"]["filename"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha: str, progress=print) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256(destination) == expected_sha:
        progress(f"Already verified: {destination.name}")
        return
    part = destination.with_name(destination.name + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "StorageNativeIntelligence/0.1"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
            total = int(response.headers.get("Content-Length", 0))
            downloaded, next_notice = 0, 0
            while block := response.read(4 * 1024 * 1024):
                out.write(block)
                digest.update(block)
                downloaded += len(block)
                if downloaded >= next_notice:
                    progress(f"{destination.name}: {downloaded / 1e6:.0f} MB"
                             + (f" / {total / 1e6:.0f} MB" if total else ""))
                    next_notice = downloaded + 128 * 1024 * 1024
            out.flush()
            os.fsync(out.fileno())
        if digest.hexdigest() != expected_sha:
            raise ValueError(f"Checksum mismatch for {destination.name}; file was not installed")
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)


def find_binary(name: str) -> Path:
    local = ROOT / ".runtime" / LOCK["runtime_release"]
    matches = sorted(local.rglob(name)) if local.exists() else []
    for candidate in matches:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    external = shutil.which(name)
    if external:
        return Path(external)
    raise FileNotFoundError(f"{name} not found. Run: python3 -m storage_ai setup")


def install(progress=print) -> None:
    key = f"{platform.system()}-{platform.machine()}"
    asset = LOCK["runtime"].get(key)
    if asset is None:
        # A user-installed CPU build is the portable fallback.
        find_binary("llama-server")
        progress(f"Using installed llama.cpp on {key}")
    else:
        runtime_root = ROOT / ".runtime"
        runtime_root.mkdir(exist_ok=True)
        archive = runtime_root / f"{LOCK['runtime_release']}-{key}.tar.gz"
        target = runtime_root / LOCK["runtime_release"]
        marker = target / ".verified-archive-sha256"
        if not marker.exists() or marker.read_text().strip() != asset["sha256"]:
            download(asset["url"], archive, asset["sha256"], progress)
            with tempfile.TemporaryDirectory(dir=runtime_root) as temp:
                unpacked = Path(temp) / "unpacked"
                unpacked.mkdir()
                with tarfile.open(archive) as bundle:
                    bundle.extractall(unpacked, filter="data")
                # Keep libraries beside the distributed binaries.
                (unpacked / ".verified-archive-sha256").write_text(asset["sha256"] + "\n")
                if target.exists():
                    shutil.rmtree(target)
                unpacked.replace(target)
            archive.unlink()
        progress(f"Runtime: {find_binary('llama-server')}")
    model = LOCK["model"]
    required = model["bytes"] + 512 * 1024 * 1024
    if not DEFAULT_MODEL.exists() and shutil.disk_usage(ROOT).free < required:
        raise OSError("At least 1.7 GB of free disk space is required for setup")
    url = (f"https://huggingface.co/{model['repository']}/resolve/"
           f"{model['revision']}/{model['filename']}")
    download(url, DEFAULT_MODEL, model["sha256"], progress)
    progress(f"Model verified: {DEFAULT_MODEL}")
