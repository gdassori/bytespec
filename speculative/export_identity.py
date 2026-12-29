"""Content identity for a local, immutable OpenVINO export directory."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _members(root):
    paths = []
    def raise_error(error):
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=raise_error):
        for name in dirs + files:
            path = Path(directory) / name
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f"Export must contain only regular files: {path.relative_to(root)}")
            paths.append(path)
    return sorted(paths, key=lambda p: p.relative_to(root).as_posix())


def fingerprint_export(root: Path) -> dict:
    """Hash every file in bounded chunks; bind relative paths and sizes.

    This detects ordinary persistent changes, not malicious concurrent edits.
    The caller must keep the export immutable throughout the experiment.
    """
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular export directory")
    paths = _members(root)
    if not paths:
        raise ValueError("Empty export directory")
    entries = []
    signatures = []
    for path in paths:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Export member changed type")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        signature = _signature(before)
        if _signature(path.lstat()) != signature:
            raise RuntimeError("Export changed while hashing")
        signatures.append(signature)
        entries.append({"path": path.relative_to(root).as_posix(),
                        "bytes": before.st_size, "sha256": digest.hexdigest()})
    if _members(root) != paths or any(
            _signature(path.lstat()) != signature
            for path, signature in zip(paths, signatures)):
        raise RuntimeError("Export changed while hashing")
    manifest = json.dumps(entries, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True).encode("ascii")
    return {"algorithm": "sha256-canonical-file-list-v1",
            "sha256": sha256(manifest).hexdigest(),
            "total_bytes": sum(e["bytes"] for e in entries), "files": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(fingerprint_export(args.model), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
