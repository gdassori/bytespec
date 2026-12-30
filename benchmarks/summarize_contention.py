"""Validate and summarize raw within-round contention evidence offline."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median

from benchmarks.npu_probe import verified_execution
from benchmarks.run_contention import overlap_ns


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON float outside finite range")
    return parsed


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def equal_metric(actual, expected, label):
    require(type(actual) in (float, int) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f"Inconsistent {label}")


def worker_rate(worker, duration_ns, logical_bytes):
    intervals = worker["intervals_ns"]
    require(type(intervals) is list and bool(intervals), "Missing request intervals")
    last = 0
    lengths = []
    for interval in intervals:
        require(type(interval) is list and len(interval) == 2, "Invalid interval")
        a, b = interval
        require(integer(a, 0, duration_ns) and integer(b, 0, duration_ns)
                and last <= a < b, "Unordered, overlapping or out-of-window interval")
        last = b
        lengths.append((b - a) / 1e9)
    count = len(lengths)
    require(type(worker["completed"]) is int and worker["completed"] == count,
            "Inconsistent completed requests")
    rate = count / (duration_ns / 1e9)
    equal_metric(worker["requests_per_second"], rate, "request throughput")
    equal_metric(worker["median_seconds"], median(lengths), "median latency")
    equal_metric(worker["p95_seconds"], sorted(lengths)[math.ceil(.95 * count) - 1],
                 "p95 latency")
    if logical_bytes:
        equal_metric(worker["logical_gb_s"], rate * logical_bytes / 1e9,
                     "logical copy throughput")
    else:
        require(worker["logical_gb_s"] is None, "Unexpected logical byte metric")
    return rate


def _validate(report):
    require(type(report["schema_version"]) is int and report["schema_version"] == 1
            and report["type"] == "contention_experiment" and report["status"] == "ok",
            "Expected a successful v1 contention report")
    require(isinstance(report["git_revision"], str)
            and re.fullmatch(r"[0-9a-f]{40}", report["git_revision"]) is not None,
            "Missing Git revision")
    config = report["config"]
    devices, rounds, seconds = config["devices"], config["rounds"], config["seconds"]
    require(type(devices) is list and bool(devices)
            and all(d in ("CPU", "GPU", "NPU") for d in devices)
            and len(set(devices)) == len(devices), "Invalid devices")
    require(integer(rounds, 1, 20) and positive(seconds) and .1 <= seconds <= 60
            and integer(config["width"], 16, 4096)
            and integer(config["size_mib"], 1, 1024)
            and integer(config["warmup"], 1, 100)
            and type(config["seed"]) is int
            and config["cpu_workload"] in ("copy", "matmul"), "Invalid configuration")
    duration_ns = int(seconds * 1e9)
    workloads = report["workloads"]
    require(type(workloads) is dict and set(workloads) == set(devices),
            "Incomplete workload inventory")
    logical = {}
    for device in devices:
        w = workloads[device]
        require(type(w) is dict and w["execution_verified"] is True
                and type(w["execution_devices"]) is list
                and verified_execution(device, w["execution_devices"]),
                f"Unverified workload device: {device}")
        copy = device == "CPU" and config["cpu_workload"] == "copy"
        if copy:
            require(w["workload"] == "numpy_copy"
                    and w["source_bytes"] == config["size_mib"] * 2**20,
                    "Unexpected CPU copy configuration")
        else:
            require(w["workload"] == "synthetic_fp16_matmul_batch1"
                    and w["width"] == config["width"], "Unexpected MatMul configuration")
        logical[device] = 2 * config["size_mib"] * 2**20 if copy else 0

    groups = [g for n in range(1, len(devices) + 1) for g in combinations(devices, n)]
    expected = {(i, group) for i in range(rounds) for group in groups}
    rates, rows = {}, {}
    observations = report["observations"]
    require(type(observations) is list and len(observations) == len(expected),
            "Incomplete observation grid")
    for row in observations:
        require(type(row) is dict and type(row["case"]) is list,
                "Malformed observation case")
        index, group = row["round"], tuple(row["case"])
        require(type(index) is int and (index, group) in expected
                and (index, group) not in rows, "Duplicate or unexpected observation")
        require(row["status"] == "ok" and type(row["workers"]) is dict
                and set(row["workers"]) == set(group),
                "Failed or incomplete observation")
        equal_metric(row["duration_seconds"], seconds, "measurement duration")
        rates[index, group] = {
            device: worker_rate(row["workers"][device], duration_ns, logical[device])
            for device in group
        }
        overlap = overlap_ns([row["workers"][d]["intervals_ns"] for d in group])
        require(len(group) == 1 or overlap > 0, "Missing host-call overlap")
        equal_metric(row["host_call_overlap_seconds"], overlap / 1e9, "host overlap seconds")
        equal_metric(row["host_call_overlap_fraction"], overlap / duration_ns, "host overlap fraction")
        rows[index, group] = row
    require(set(rows) == expected, "Incomplete observation grid")

    summaries = []
    for group in groups:
        for device in group:
            ratios, absolute = [], []
            for index in range(rounds):
                rate = rates[index, group][device]
                ratio = rate / rates[index, (device,)][device]
                equal_metric(rows[index, group]["workers"][device]["throughput_ratio_to_solo"],
                             ratio, "paired throughput ratio")
                ratios.append(ratio)
                absolute.append(rate)
            summaries.append({
                "case": list(group), "device": device,
                "paired_rounds": rounds, "ratios": ratios,
                "median_ratio_to_solo": median(ratios),
                "min_ratio_to_solo": min(ratios), "max_ratio_to_solo": max(ratios),
                "median_requests_per_second": median(absolute),
            })
    return summaries


def summarize(raw: bytes) -> dict:
    """Recompute paired metrics; do not authenticate the producer or device."""
    try:
        report = json.loads(raw, object_pairs_hook=unique_object,
                            parse_constant=reject_constant, parse_float=finite_float)
        summaries = _validate(report)
        return {
            "schema_version": 1, "type": "offline_contention_summary",
            "source_sha256": sha256(raw).hexdigest(),
            "git_revision": report["git_revision"], "config": report["config"],
            "scope": "Within-session descriptive statistics; host requests only",
            "hardware_execution_independently_verified": False,
            "physical_dram_measured": False, "confidence_interval": None,
            "results": summaries,
        }
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed contention report") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = summarize(args.input.read_bytes())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
