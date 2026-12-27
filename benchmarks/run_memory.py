"""Compile and execute a reproducible CPU streaming benchmark on Linux."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path(__file__).with_name("memory.cpp")
FLAGS = ["-std=c++20", "-O3", "-march=native", "-pthread", "-Wall", "-Wextra", "-Werror"]
MIB = 1024 * 1024


def integers(value: str, minimum: int, maximum: int) -> list[int]:
    try:
        values = [int(x) for x in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from exc
    if not values or any(not minimum <= x <= maximum for x in values):
        raise argparse.ArgumentTypeError(f"Values must be in [{minimum}, {maximum}]")
    return list(dict.fromkeys(values))


def read_field(path: Path, field: str) -> str | None:
    try:
        for line in path.read_text().splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() == field:
                return value.strip()
    except OSError:
        pass
    return None


def mem_available() -> int | None:
    raw = read_field(Path("/proc/meminfo"), "MemAvailable")
    limits: list[int] = [int(raw.split()[0]) * 1024] if raw else []
    # Linux cgroup v2 may enforce a smaller memory budget than host MemAvailable.
    try:
        relative = next(
            line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
        root = Path("/sys/fs/cgroup")
        current = root / relative.lstrip("/")
        # Include ancestor limits, and handle a container-mounted cgroup root.
        for directory in [root, current, *current.parents]:
            if directory != root and root not in directory.parents:
                continue
            try:
                maximum = (directory / "memory.max").read_text().strip()
                used = int((directory / "memory.current").read_text().strip())
                if maximum != "max":
                    limits.append(max(0, int(maximum) - used))
            except (OSError, ValueError):
                continue
    except (OSError, StopIteration, IndexError):
        pass
    return min(limits) if limits else None


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, text=True, capture_output=True).stdout


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(SOURCE.parent), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=lambda x: integers(x, 1, 16384), default=[256, 1024])
    parser.add_argument("--threads", type=lambda x: integers(x, 1, 256), default=[1, 2, 4, 8])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--mode", choices=["read", "copy", "both"], default="both")
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file; never overwritten")
    parser.add_argument("--note", default="", help="Power, thermal and other experimental conditions")
    args = parser.parse_args()
    if not 1 <= args.repeat <= 1000 or not 0 <= args.warmup <= 1000:
        parser.error("repeat must be 1..1000 and warmup 0..1000")
    if args.output.exists():
        parser.error("output already exists")
    modes = ["read", "copy"] if args.mode == "both" else [args.mode]
    budget = mem_available()
    required = max(args.sizes) * MIB * (2 if "copy" in modes else 1)
    if budget is not None and required > budget * 0.6:
        parser.error("buffer allocation exceeds 60% of estimated available memory; reduce --sizes")
    if budget is None:
        print("Warning: available memory could not be estimated.", file=sys.stderr)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if affinity is not None and max(args.threads) > len(affinity):
        print("Warning: thread counts exceed the available CPU affinity mask.", file=sys.stderr)

    compiler = run([args.cxx, "--version"]).splitlines()[0]
    meta = {
        "type": "metadata", "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kernel": platform.release(), "architecture": platform.machine(),
        "cpu_model": read_field(Path("/proc/cpuinfo"), "model name"),
        "cpu_affinity": affinity, "mem_available_bytes_estimate": budget,
        "compiler": compiler, "compiler_flags": FLAGS, "git_revision": git_revision(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "args": {"sizes_mib": args.sizes, "threads": args.threads, "repeat": args.repeat,
                 "warmup": args.warmup, "modes": modes, "note": args.note},
        "traffic_metric": "logical_bytes; not measured DRAM traffic",
    }
    with tempfile.TemporaryDirectory(prefix="bytespec-") as directory:
        binary = Path(directory) / "memory-bench"
        subprocess.run([args.cxx, *FLAGS, str(SOURCE), "-o", str(binary)], check=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            def write(record: dict) -> None:
                file.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
                file.flush()

            write(meta)
            for mode in modes:
                for size in args.sizes:
                    for threads in args.threads:
                        stdout = run([str(binary), mode, str(size), str(threads),
                                      str(args.repeat), str(args.warmup)])
                        samples = [json.loads(line) for line in stdout.splitlines() if line]
                        if len(samples) != args.repeat:
                            raise RuntimeError("Unexpected sample count")
                        for index, sample in enumerate(samples):
                            if (sample["sample"] != index or sample["mode"] != mode
                                or sample["threads"] != threads or sample["source_bytes"] != size * MIB
                                or sample["validated"] is not True):
                                raise RuntimeError(f"Invalid benchmark sample: {sample}")
                            write({"type": "sample", **sample})
                        median = statistics.median(s["logical_gb_s"] for s in samples)
                        write({"type": "summary", "schema_version": 1, "mode": mode,
                               "source_bytes": size * MIB, "threads": threads,
                               "sample_count": len(samples), "median_logical_gb_s": median,
                               "min_logical_gb_s": min(s["logical_gb_s"] for s in samples),
                               "max_logical_gb_s": max(s["logical_gb_s"] for s in samples)})
                        print(f"{mode:4} {size:5} MiB {threads:3} threads: {median:8.2f} logical GB/s")
            write({"type": "complete", "schema_version": 1})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        print(f"Command failed: {error.cmd}\n{error.stderr or ''}", file=sys.stderr)
        raise SystemExit(1) from error
