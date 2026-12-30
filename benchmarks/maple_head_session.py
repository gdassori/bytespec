"""One cache-only, unprivileged projection control on the dedicated ThinkPad."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import time

from benchmarks import maple_head as head, maple_session as maple, maple_weights, model_cache
from benchmarks import thinkpad_session as hw


def cached_head(report, root, target):
    """Read a verified cache hit without publishing, repairing or fetching weights."""
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise hw.Deferred("Private model cache required")
    expected, size = maple.MODELS[maple.B], maple.MODEL_BYTES[maple.B]
    if shutil.disk_usage(target.parent).free < model_cache.RESERVE + maple_weights.HEAD_BYTES:
        raise hw.Deferred("Insufficient free space for temporary head")
    fd = os.open(root / expected, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o400 or info.st_size != size):
            raise hw.Deferred("Expected a read-only runner-owned cached model")
        report["projection"] = head.extract(source, target, size, expected, lambda: hw.check(report))
    report["model"] = dict(name=maple.filename(maple.B), sha256=expected, bytes=size, cache="hit")


def run(report, work, root):
    metadata = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next(line.split(":", 1)[1].strip() for line in metadata if line.startswith("model name"))
    flags = [set(line.split(":", 1)[1].split()) for line in metadata if line.startswith("flags")]
    if "255H" not in cpu or not flags or not all({"avx2", "f16c"} <= f for f in flags):
        raise hw.Deferred("Expected the 255H with AVX2 and F16C")
    report["cpu"] = cpu
    compiler = shutil.which("cc", path=os.defpath)
    if compiler is None:
        raise hw.Deferred("System C compiler unavailable")
    env = {"PATH": os.defpath, "LC_ALL": "C", "TMPDIR": str(work)}
    binary, weights = work / "project", work / "head.bin"
    report["phase"] = "compile"
    version = maple.guarded(report, [compiler, "--version"], work, 10, env)
    report.update(compiler=version.decode().splitlines()[0], flags=list(head.FLAGS),
                  source_sha256=sha256(head.SOURCE.read_bytes()).hexdigest())
    maple.guarded(report, [compiler, *head.FLAGS, str(head.SOURCE), "-o", str(binary)], work, 60, env)
    report["phase"] = "extract"
    hw.wait_ready(report)
    cached_head(report, root, weights)
    report["phase"] = "project"
    # Cool the machine after hashing the entire cache entry. Admission is checked again.
    time.sleep(10)
    data = maple.guarded(report, [str(binary), str(weights)], work, 150, env)
    raw = json.loads(data)
    report.update(raw=raw, summary=head.summarize(raw))


def session(output):
    report = dict(schema_version=1, type="maple_head", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  started_utc=hw.now(), kernel=platform.release(), conditions=[], phase="preflight",
                  status="failed", start_below_c=hw.START_C, stop_at_c=hw.STOP_C,
                  scope="Real Q4_K output weights and synthetic int8 inputs. Projection time only.")
    try:
        hw.wait_ready(report)
        with maple.efficiency_cores(report), tempfile.TemporaryDirectory(dir=output) as tmp:
            if len(report["affinity"]) != 1:
                raise hw.Deferred("Exactly one E-core required")
            run(report, Path(tmp), Path.home() / ".cache" / "bytespec" / "models-v1")
        report.update(status="ok", phase="complete")
    except (hw.Deferred, FileNotFoundError) as exc:
        report.update(status="deferred", reason=str(exc))
    except (OSError, RuntimeError, ValueError, TypeError, IndexError, KeyError, StopIteration,
            subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = hw.now()
    with (output / "head.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False, indent=2)
    print("MAPLE_HEAD", report["status"], report["phase"], report.get("summary", {}))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1])))
