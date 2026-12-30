"""Audit successful request-path reports against a pinned session, offline."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from benchmarks import npu_calls as calls
from benchmarks import thinkpad_session as hw
from benchmarks.npu_probe import verified_execution
from benchmarks.summarize_contention import (
    equal_metric, finite_float, reject_constant, require, unique_object,
)

COUNTERS = ("user_cpu_us", "system_cpu_us", "voluntary_switches",
            "involuntary_switches", "minor_faults", "major_faults")
DEVICES = ("CPU", "NPU")
PHASES = ("preflight", "dependencies", "probe-CPU", "probe-GPU", "probe-NPU",
          "cooldown-copy", "contention-copy", "cooldown-matmul",
          "contention-matmul", "request-paths-CPU", "request-paths-NPU")


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_float=finite_float, parse_constant=reject_constant)


def nonnegative_integer(value):
    return type(value) is int and value >= 0


def validate_session(session, revision, run_id, attempt):
    require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision)
            is not None, "Expected full commit SHA")
    version = session["schema_version"]
    require(type(version) is int and version in (1, 2)
            and session["type"] == "thinkpad_session" and session["status"] == "ok"
            and session["phase"] == "complete", "Expected completed ThinkPad session")
    require(session["git_revision"] == revision and session["run_id"] == str(run_id)
            and session["attempt"] == str(attempt), "Session identity mismatch")
    events = ("push", "schedule", "workflow_dispatch")
    if version == 2:
        hw.require_telemetry_policy(session)
        events += ("pull_request",)
    else:
        require("thermal_policy" not in session and session.get("start_below_c") == 80
                and session.get("stop_at_c") == 95, "Unexpected thermal guard policy")
    require(session["event"] in events, "Unexpected session event")
    require(set(session["probes"]) == {"CPU", "GPU", "NPU"},
            "Missing device probe reports")
    for device, reported in session["probes"].items():
        require(type(reported) is list and verified_execution(device, reported),
                f"Unexpected probe device: {device}")
    require(set(session["request_paths"]) == set(DEVICES),
            "Missing request-path session summaries")
    samples = session["conditions"]
    require(type(samples) is list and bool(samples), "Missing conditions")
    grouped = {phase: [] for phase in PHASES}
    order = []
    for sample in samples:
        phase = sample["phase"]
        temp = sample.get("cpu_max_c")
        require(phase in grouped and sample.get("ac_online") is True
                and "cpu_max_c" in sample and hw.valid_temperature(temp)
                and (version == 2 or temp is not None and temp < 95), "Invalid condition")
        if not order or order[-1] != phase:
            order.append(phase)
        grouped[phase].append(temp)
    require(tuple(order) == PHASES, "Incomplete or out-of-order guard phases")
    if version == 1:
        for phase in ("preflight", "dependencies", "cooldown-copy", "cooldown-matmul"):
            require(grouped[phase][-1] < 80, f"Missing cool admission: {phase}")
    for phase in ("probe-CPU", "probe-GPU", "probe-NPU",
                  "contention-copy", "contention-matmul"):
        require(len(grouped[phase]) >= 2, f"Missing start/end samples: {phase}")
    for device in DEVICES:
        temps = grouped["request-paths-" + device]
        ready = 0 if version == 2 else next((i for i, t in enumerate(temps[:7]) if t < 80), None)
        require(ready is not None and len(temps) >= ready + 3,
                f"Missing admission or worker guard samples: {device}")
    return hw.peak_temperature(samples)


def validate_report(report, session, device):
    require(type(report["schema_version"]) is int and report["schema_version"] == 1
            and report["type"] == "openvino_request_paths" and report["status"] == "ok",
            "Expected successful v1 request-path report")
    require(report["git_revision"] == session["git_revision"]
            and report["requested_device"] == device and report["kernel"] == session["kernel"],
            "Request-path identity mismatch")
    for key in ("device_name", "openvino_version", "numpy_version"):
        require(isinstance(report[key], str) and bool(report[key].strip()),
                f"Missing {key}")
    for key, expected in (("rounds", calls.ROUNDS), ("calls_per_block", calls.CALLS),
                          ("warmup_per_mode", calls.WARMUP)):
        require(type(report[key]) is int and report[key] == expected,
                f"Unexpected {key}")
    results = report["results"]
    require(type(results) is list and [row["width"] for row in results] == list(calls.WIDTHS)
            and all(type(row["width"]) is int for row in results), "Unexpected width grid")
    supervisor = session["request_paths"][device]
    require(set(supervisor) == {str(w) for w in calls.WIDTHS}, "Incomplete supervisor widths")
    summary = {}
    for row in results:
        width = row["width"]
        reported = row["execution_devices"]
        require(type(reported) is list and verified_execution(device, reported),
                f"Unexpected execution device: {device}")
        blocks = row["blocks"]
        require(type(blocks) is list, "Invalid block grid")
        for block in blocks:
            require(type(block["round"]) is int, "Invalid round index")
            samples = block["request_ns"]
            require(type(samples) is list and len(samples) == calls.CALLS
                    and all(type(n) is int and n > 0 for n in samples),
                    "Invalid request durations")
            wall = block["block_wall_ns"]
            require(type(wall) is int and wall >= sum(samples), "Inconsistent block wall time")
            err = block["max_abs_error"]
            require(type(err) in (int, float) and math.isfinite(err) and err >= 0,
                    "Invalid reported numerical error")
            require(all(nonnegative_integer(block[key]) for key in COUNTERS),
                    "Invalid process usage counters")
        derived = calls.summarize(blocks)
        stored = row["summary"]
        observed = supervisor[str(width)]
        require(set(stored) == set(observed) == set(calls.MODES), "Incomplete mode summaries")
        mapping_wall_ns = sum(b["block_wall_ns"] for b in blocks if b["mode"] == "mapping")
        for mode, metrics in derived.items():
            previous = stored[mode]
            for key in ("median_request_ns", "median_ratio"):
                equal_metric(previous[key], metrics[key], key)
            equal_metric(observed[mode], metrics["median_ratio"], "supervisor median ratio")
            actual = previous["paired_mapping_over_mode"]
            expected = metrics["paired_mapping_over_mode"]
            require(type(actual) is list and len(actual) == len(expected), "Incomplete paired ratios")
            for a, b in zip(actual, expected):
                equal_metric(a, b, "paired ratio")
            group = [b for b in blocks if b["mode"] == mode]
            count = len(group) * calls.CALLS
            metrics["min_ratio"] = min(expected)
            metrics["max_ratio"] = max(expected)
            metrics["paired_wins"] = sum(ratio > 1 for ratio in expected)
            metrics["median_block_wall_ns"] = median(b["block_wall_ns"] for b in group)
            wall_ns = sum(b["block_wall_ns"] for b in group)
            totals = {key: sum(b[key] for b in group) for key in COUNTERS}
            metrics["total_block_wall_ns"] = wall_ns
            metrics["total_wall_mapping_over_mode"] = mapping_wall_ns / wall_ns
            metrics["total_usage"] = totals
            metrics["per_request_usage"] = {key: value / count for key, value in totals.items()}
            metrics["system_cpu_over_wall"] = totals["system_cpu_us"] * 1000 / wall_ns
            metrics["max_reported_abs_error"] = max(b["max_abs_error"] for b in group)
        summary[str(width)] = derived
    return summary


def audit(session_raw, cpu_raw, npu_raw, *, revision, run_id, attempt):
    """Check internal evidence consistency, not artifact authenticity."""
    try:
        session = decode(session_raw)
        hottest = validate_session(session, revision, run_id, attempt)
        reports = {"CPU": decode(cpu_raw), "NPU": decode(npu_raw)}
        results = {device: validate_report(report, session, device)
                   for device, report in reports.items()}
        for key in ("openvino_version", "numpy_version"):
            require(reports["CPU"][key] == reports["NPU"][key],
                    f"CPU/NPU version mismatch: {key}")
        return {"schema_version": 1, "type": "offline_request_path_audit",
                "git_revision": revision, "run_id": str(run_id), "attempt": str(attempt),
                "source_sha256": {name: sha256(raw).hexdigest() for name, raw in
                                  (("session", session_raw), ("CPU", cpu_raw), ("NPU", npu_raw))},
                "max_sampled_cpu_c": hottest, "results": results,
                "scope": "Synthetic host requests; process CPU usage aggregates threads.",
                "artifact_authenticated": False, "numerics_independently_recomputed": False,
                "mitigation_cost_measured": False, "llm_speed_measured": False}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed request-path evidence") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("session", "cpu", "npu", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.session.read_bytes(), args.cpu.read_bytes(), args.npu.read_bytes(),
                       revision=args.sha, run_id=args.run_id, attempt=args.attempt)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
