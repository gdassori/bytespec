"""One cache-only, unprivileged projection control on the dedicated ThinkPad."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import tempfile
import time

from benchmarks import maple_head as head, maple_session as maple, maple_weights, model_cache
from benchmarks import maple_tq2 as tq, thinkpad_session as hw


def cached_head(report, root, target, *, ternary=False):
    """Read a verified cache hit without publishing, repairing or fetching weights."""
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise hw.Deferred("Private model cache required")
    expected, size = maple.MODELS[maple.B], maple.MODEL_BYTES[maple.B]
    needed = tq.ROWS * tq.ROW_BYTES if ternary else maple_weights.HEAD_BYTES
    if shutil.disk_usage(target.parent).free < model_cache.RESERVE + needed:
        raise hw.Deferred("Insufficient free space for temporary tensor data")
    fd = os.open(root / expected, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o400 or info.st_size != size):
            raise hw.Deferred("Expected a read-only runner-owned cached model")
        extract = tq.extract if ternary else head.extract
        report["projection"] = extract(source, target, size, expected, lambda: hw.check(report))
    report["model"] = dict(name=maple.filename(maple.B), sha256=expected, bytes=size, cache="hit")


def run(report, work, root):
    metadata = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next(line.split(":", 1)[1].strip() for line in metadata if line.startswith("model name"))
    flags = [set(line.split(":", 1)[1].split()) for line in metadata if line.startswith("flags")]
    if "255H" not in cpu or not flags or not all({"avx2", "f16c"} <= f for f in flags):
        raise hw.Deferred("Expected the 255H with AVX2 and F16C")
    ternary = report.get("type") == "maple_tq2"
    if ternary and not all("avx_vnni" in f for f in flags):
        raise hw.Deferred("Ternary control requires AVX-VNNI")
    report["cpu"] = cpu
    compiler = shutil.which("cc", path=os.defpath)
    if compiler is None:
        raise hw.Deferred("System C compiler unavailable")
    env = {"PATH": os.defpath, "LC_ALL": "C", "TMPDIR": str(work)}
    binary, weights = work / "project", work / ("tq2.bin" if ternary else "head.bin")
    report["phase"] = "compile"
    version = maple.guarded(report, [compiler, "--version"], work, 10, env)
    control = tq if ternary else head
    report.update(compiler=version.decode().splitlines()[0], flags=list(control.FLAGS),
                  source_sha256=sha256(control.SOURCE.read_bytes()).hexdigest())
    if ternary:
        commands = tq.commands(compiler, binary)
        report["isa_flags"] = [flag for cmd in commands for flag in cmd if flag.endswith("avxvnni")]
    else:
        commands = [[compiler, *head.FLAGS, str(head.SOURCE), "-o", str(binary)]]
    for command in commands:
        maple.guarded(report, command, work, 60, env)
    report["phase"] = "extract"
    hw.wait_ready(report)
    cached_head(report, root, weights, ternary=ternary)
    report["phase"] = "project"
    # Cool the machine after hashing the entire cache entry. Admission is checked again.
    time.sleep(10)
    data = maple.guarded(report, [str(binary), str(weights)], work, 150, env)
    raw = json.loads(data)
    report.update(raw=raw, summary=control.summarize(raw))


def session(output, *, ternary=False):
    kind = "tq2" if ternary else "head"
    layout = "TQ2_0 Q/K/V/O" if ternary else "Q4_K output"
    report = dict(schema_version=1, type="maple_" + kind, git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  started_utc=hw.now(), kernel=platform.release(), conditions=[], phase="preflight",
                  status="failed", start_below_c=hw.START_C, stop_at_c=hw.STOP_C,
                  scope=f"Real {layout} weights and synthetic int8 inputs. Projection time only.")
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
    with (output / f"{kind}.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False, indent=2)
    print(report["type"].upper(), report["status"], report["phase"], report.get("summary", {}))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--projection", choices=("head", "tq2"), default="head")
    args = parser.parse_args()
    raise SystemExit(session(args.output, ternary=args.projection == "tq2"))
