"""Verified model weights shared by jobs of one Linux runner account."""
from contextlib import contextmanager
import errno
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import stat
import time

CAPACITY = 44 * 1024**3
RESERVE = 4 * 1024**3
KEY = re.compile(r"[0-9a-f]{64}")


class CacheUnavailable(Exception):
    """The cache is busy or cannot accommodate this download."""


def fingerprint(path, check, *, paced=False):
    """Hash every byte. Optionally yield between small bursts outside inference."""
    digest = sha256()
    interval = (32 if paced else 256) * 1024**2
    if paced:
        check()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024**2):
            digest.update(chunk)
            if stream.tell() % interval == 0:
                check()
                if paced:
                    time.sleep(0.05)
                    check()
    check()
    return digest.hexdigest()


@contextmanager
def locked(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise CacheUnavailable("Expected a private runner-owned model cache")
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CacheUnavailable("Another job is preparing model weights") from exc
        for stale in root.glob(".partial-*"):
            if stat.S_ISREG(stale.lstat().st_mode):
                stale.unlink()
        yield


def reserve(root, maximum, partial, scratch):
    entries = []
    for path in root.iterdir():
        if path != partial and KEY.fullmatch(path.name.removeprefix(".resume-")):
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                entries.append((info.st_mtime_ns, path, info))
    used = sum(info.st_size for _, _, info in entries)
    for _, path, info in sorted(entries):
        if used + maximum + scratch <= CAPACITY:
            break
        if info.st_nlink == 1:
            path.unlink()
            used -= info.st_size
    retained = partial.stat().st_size if partial.exists() else 0
    if (used + maximum + scratch > CAPACITY
            or shutil.disk_usage(root).free < maximum - retained + scratch + RESERVE):
        raise CacheUnavailable("Insufficient space for the model and disk reserve")


def link_or_copy(entry, destination, check):
    try:
        destination.hardlink_to(entry)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # A runner may put its temporary workspace on another volume.
        with entry.open("rb") as source, destination.open("xb") as target:
            try:
                while block := source.read(8 * 1024**2):
                    target.write(block)
                    if target.tell() % (256 * 1024**2) == 0:
                        check()
                target.flush()
                destination.chmod(0o400)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise


def materialize(destination, expected, maximum, download, check, *, root=None,
                resume=False, scratch=0):
    """For resumable downloads maximum is exact and the callback appends to a prefix."""
    if not KEY.fullmatch(expected) or not 0 < maximum <= CAPACITY or not 0 <= scratch <= CAPACITY - maximum:
        raise ValueError("Invalid model SHA-256 or size bound")
    if root is None:
        root = Path.home() / ".cache" / "bytespec" / "models-v1"
    entry = root / expected
    outcome = "miss"
    with locked(root):
        check()
        if entry.is_symlink():
            raise CacheUnavailable("Invalid cache entry")
        if entry.exists():
            info = entry.stat()
            if not stat.S_ISREG(info.st_mode):
                raise CacheUnavailable("Invalid cache entry")
            size_ok = info.st_size == maximum if resume else 0 < info.st_size <= maximum
            if size_ok and fingerprint(entry, check) == expected:
                outcome = "hit"
                entry.touch()
            else:
                outcome = "repaired"
                entry.unlink()
        if outcome != "hit":
            stage = root / ((".resume-" if resume else ".partial-") + expected)
            if stage.is_symlink():
                raise CacheUnavailable("Invalid staged model")
            if stage.exists():
                info = stage.stat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise CacheUnavailable("Invalid staged model")
                if info.st_size > maximum:
                    stage.unlink()
            reserve(root, maximum, stage, scratch)
            stage.touch(mode=0o600)
            try:
                if stage.stat().st_size < maximum:
                    download(stage)
                size = stage.stat().st_size
                if resume and size < maximum:
                    raise CacheUnavailable("Incomplete model retained for resume")
                if not 0 < size <= maximum or fingerprint(stage, check) != expected:
                    stage.unlink()
                    raise ValueError(f"Wrong size or SHA-256 for {destination.name}")
                stage.chmod(0o400)
                stage.replace(entry)
            finally:
                if not resume or (stage.exists() and not 0 < stage.stat().st_size <= maximum):
                    stage.unlink(missing_ok=True)
        link_or_copy(entry, destination, check)
        check()
    return outcome
