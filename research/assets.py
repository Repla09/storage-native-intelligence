"""Download only revision-pinned, hash-checked public training weights."""

import hashlib
import json
from pathlib import Path
import urllib.request

from storage_ai.setup import download, sha256

HERE = Path(__file__).resolve().parent


def main():
    lock = json.loads((HERE / "models.lock.json").read_text())
    for size, spec in lock.items():
        root = HERE / "models" / size
        root.mkdir(parents=True, exist_ok=True)
        for entry in spec["files"]:
            name = entry["rfilename"]
            path = root / name
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
            if "lfs" in entry:
                download(url, path, entry["lfs"]["sha256"])
            else:
                def valid(blob):
                    header = f"blob {len(blob)}\0".encode()
                    return hashlib.sha1(header + blob).hexdigest() == entry["blobId"]
                if path.exists() and valid(path.read_bytes()):
                    continue
                with urllib.request.urlopen(url, timeout=60) as response:
                    data = response.read()
                if not valid(data):
                    raise ValueError(f"Git blob checksum mismatch: {name}")
                path.write_bytes(data)
        manifest = {p.name: sha256(p) for p in root.iterdir() if p.is_file()}
        (root / "download-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Verified training model: {size}", flush=True)


if __name__ == "__main__":
    main()
