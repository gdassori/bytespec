"""Measure host-observed contention between CPU streaming and explicit OpenVINO devices."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import threading
import time

try:
    from .npu_probe import verified_execution
except ImportError:  # Direct script execution.
    from npu_probe import verified_execution


def overlap_ns(groups):
    """Intersection of unions of sorted, non-overlapping request intervals."""
    if not groups or any(not intervals for intervals in groups):
        return 0
    cursors = [0] * len(groups)
    total = 0
    while all(i < len(g) for i, g in zip(cursors, groups)):
        current = [g[i] for i, g in zip(cursors, groups)]
        end = min(b for _, b in current)
        total += max(0, end - max(a for a, _ in current))
        for j, (_, b) in enumerate(current):
            if b == end:
                cursors[j] += 1
    return total


def summarize(samples, start, end, logical_bytes=0):
    """Only count requests fully contained in the common measurement window."""
    completed = [(a, b) for a, b in samples if start <= a < b <= end]
    if not completed:
        raise RuntimeError("No complete requests inside the measurement window")
    seconds = (end - start) / 1e9
    latencies = [(b - a) / 1e9 for a, b in completed]
    return {
        "intervals_ns": [[a - start, b - start] for a, b in completed],
        "completed": len(completed),
        "median_seconds": statistics.median(latencies),
        "p95_seconds": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        "requests_per_second": len(completed) / seconds,
        "logical_gb_s": len(completed) * logical_bytes / seconds / 1e9
        if logical_bytes else None,
    }


def measure(workloads, seconds, *, clock=time.monotonic_ns):
    """Start warmed workers together and measure complete host calls, not device counters."""
    if not workloads or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("A positive duration and at least one worker are required")
    duration_ns = int(seconds * 1e9)
    if duration_ns < 1:
        raise ValueError("Duration too short")
    window = []

    def start_window():
        start = clock()
        window.extend((start, start + duration_ns))

    barrier = threading.Barrier(len(workloads), action=start_window, timeout=30)

    def worker(workload):
        barrier.wait()
        start, end = window
        samples = []
        while clock() < end:
            a = clock()
            workload.run()
            b = clock()
            samples.append((a, b))
        workload.validate()
        return summarize(samples, start, end, workload.logical_bytes)

    with ThreadPoolExecutor(max_workers=len(workloads)) as pool:
        futures = {name: pool.submit(worker, w) for name, w in workloads.items()}
        metrics = {name: f.result() for name, f in futures.items()}
    shared = overlap_ns([m["intervals_ns"] for m in metrics.values()])
    return {
        "duration_seconds": seconds,
        "host_call_overlap_seconds": shared / 1e9,
        "host_call_overlap_fraction": shared / duration_ns,
        "workers": metrics,
        "status": "ok" if len(metrics) == 1 or shared > 0 else "no_observed_overlap",
    }


class StreamingCopy:
    """Preallocated NumPy CPU copy with logical read plus write byte accounting."""

    def __init__(self, np, size_mib):
        self.np = np
        self.source = np.arange(size_mib * 2**20 // 4, dtype=np.uint32)
        self.destination = np.empty_like(self.source)
        self.logical_bytes = 2 * self.source.nbytes
        self.metadata = {"workload": "numpy_copy", "source_bytes": self.source.nbytes,
                         "execution_devices": ["CPU"], "execution_verified": True}

    def run(self):
        self.np.copyto(self.destination, self.source)

    def validate(self):
        if not self.np.array_equal(self.destination, self.source):
            raise RuntimeError("CPU copy validation failed")


class Matmul:
    """Same fixed batch-1 FP16 graph as the standalone strict probe."""

    logical_bytes = 0

    def __init__(self, ov, np, device, width):
        self.np = np
        rng = np.random.default_rng(42)
        weights = rng.uniform(-0.25, 0.25, size=(width, width)).astype(np.float16)
        self.input = rng.uniform(-0.25, 0.25, size=(1, width)).astype(np.float16)
        self.reference = self.input.astype(np.float32) @ weights.astype(np.float32)
        parameter = ov.opset13.parameter([1, width], np.float16, name="input")
        product = ov.opset13.matmul(parameter, ov.opset13.constant(weights), False, False)
        core = ov.Core()
        start = time.perf_counter()
        self.compiled = core.compile_model(ov.Model([product], [parameter]), device)
        compile_seconds = time.perf_counter() - start
        reported = self.compiled.get_property("EXECUTION_DEVICES")
        devices = [reported] if isinstance(reported, str) else list(reported)
        if not verified_execution(device, devices):
            raise RuntimeError(f"Unverified execution for {device}: {devices}")
        self.request = self.compiled.create_infer_request()
        self.metadata = {"workload": "synthetic_fp16_matmul_batch1", "width": width,
                         "execution_devices": devices, "execution_verified": True,
                         "compile_seconds": compile_seconds}

    def run(self):
        self.request.infer({0: self.input})

    def validate(self):
        actual = self.np.asarray(self.request.get_output_tensor(0).data, dtype=self.np.float32)
        if (actual.shape != self.reference.shape or not self.np.isfinite(actual).all()
                or not self.np.allclose(actual, self.reference, rtol=0.02, atol=0.025)):
            raise RuntimeError("MatMul validation failed")


def cases(names):
    return [group for count in range(1, len(names) + 1)
            for group in combinations(names, count)]


def experiment(workloads, duration, rounds, warmup, seed):
    """Randomize case order per round; pair each contention case with its solo controls."""
    rng = random.Random(seed)
    results = []
    for index in range(rounds):
        order = cases(tuple(workloads))
        rng.shuffle(order)
        observations = []
        for group in order:
            selected = {name: workloads[name] for name in group}
            for w in selected.values():
                for _ in range(warmup):
                    w.run()
                w.validate()
            row = measure(selected, duration)
            row["case"] = list(group)
            observations.append(row)
        solo = {r["case"][0]: r["workers"][r["case"][0]]
                for r in observations if len(r["case"]) == 1}
        for row in observations:
            for name, data in row["workers"].items():
                data["throughput_ratio_to_solo"] = (
                    data["requests_per_second"] / solo[name]["requests_per_second"])
            row["round"] = index
        results.extend(observations)
    return results


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--size-mib", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-workload", choices=("copy", "matmul"), default="copy")
    parser.add_argument("--devices", nargs="+", choices=("CPU", "GPU", "NPU"),
                        default=["CPU", "GPU", "NPU"])
    parser.add_argument("--note", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (16 <= args.width <= 4096 and 1 <= args.size_mib <= 1024
            and math.isfinite(args.seconds) and 0.1 <= args.seconds <= 60
            and 1 <= args.rounds <= 20 and 1 <= args.warmup <= 100
            and len(set(args.devices)) == len(args.devices)):
        parser.error("Invalid dimensions, duration, counts or repeated devices")
    if args.output.exists():
        parser.error("Output already exists")
    report = {"schema_version": 1, "type": "contention_experiment",
              "timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "kernel": platform.release(), "architecture": platform.machine(),
              "git_revision": git_revision(),
              "cpu_affinity": sorted(os.sched_getaffinity(0)),
              "config": {k: v for k, v in vars(args).items() if k != "output"},
              "traffic_metric": "CPU logical copy bytes only; no DRAM counters collected",
              "overlap_metric": "host synchronous call overlap, not device execution overlap",
              "status": "runtime_error"}
    try:
        import numpy as np
        report["numpy_version"] = np.__version__
        if any(d != "CPU" or args.cpu_workload == "matmul" for d in args.devices):
            import openvino as ov
            report["openvino_version"] = ov.__version__
        workloads = {
            d: StreamingCopy(np, args.size_mib) if d == "CPU" and args.cpu_workload == "copy"
            else Matmul(ov, np, d, args.width) for d in args.devices
        }
        report["workloads"] = {d: w.metadata for d, w in workloads.items()}
        report["observations"] = experiment(
            workloads, args.seconds, args.rounds, args.warmup, args.seed)
        report["status"] = ("ok" if all(r["status"] == "ok" for r in report["observations"])
                            else "no_observed_overlap")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
