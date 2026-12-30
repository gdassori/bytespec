"""Recompute native ABBA timing evidence offline; never execute benchmark files."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

from benchmarks import thinkpad_session as hw
from benchmarks.tqwen.native_summary import WORKLOADS, validate

MODES = ("cpu", "vulkan", "vulkan", "cpu")


def audit(report, raw, *, revision, run_id, attempt):
    """Check complete producer reports against independently supplied raw timing rows.

    This is consistency checking, not hardware authentication or numerical parity.
    Raw maps each run index to its JSON rows and stderr text.
    """
    version = report.get("schema_version")
    if (report.get("type") != "tqwen_native_abba" or type(version) is not int or version not in (1, 2, 3)
            or report.get("status") != "ok" or report.get("phase") != "complete"):
        raise ValueError("Expected a complete native session")
    if (not re.fullmatch(r"[0-9a-f]{40}", revision)
            or report.get("git_revision") != revision
            or report.get("run_id") != str(run_id) or report.get("attempt") != str(attempt)):
        raise ValueError("Session provenance mismatch")
    if report.get("cooldown_seconds") != 90:
        raise ValueError("Unexpected native cooldown")
    if version == 3:
        hw.require_telemetry_policy(report)
    else:
        limits = (report.get("start_below_c"), report.get("stop_at_c"))
        if (not {"start_below_c", "stop_at_c"} <= report.keys()
                or version == 1 and ("thermal_policy" in report or limits != (80, 95))
                or version == 2 and (report.get("thermal_policy") != hw.NATIVE_THERMAL_POLICY
                                     or limits != (None, hw.NATIVE_MAX_C))):
            raise ValueError("Unexpected guard configuration")
    conditions = report.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("Missing guard observations")
    ready_phases = set()
    for sample in conditions:
        temp = sample.get("cpu_max_c")
        if (sample.get("ac_online") is not True or "cpu_max_c" not in sample
                or not hw.valid_temperature(temp)
                or version < 3 and (temp is None or temp >= report["stop_at_c"])):
            raise ValueError("Invalid AC or thermal observation")
        if version != 1 or temp < 80:
            ready_phases.add(sample.get("phase"))
    expected_phases = {"preflight", "device-discovery"} | {
        f"benchmark-{index}-{mode}" for index, mode in enumerate(MODES)
    }
    if not expected_phases <= ready_phases:
        raise ValueError("Missing admission observations")
    runs = report.get("runs")
    if not isinstance(runs, list) or len(runs) != len(MODES) or set(raw) != set(range(len(MODES))):
        raise ValueError("Incomplete ABBA series")
    results = []
    for index, mode in enumerate(MODES):
        run = runs[index]
        if run.get("mode") != mode or type(run.get("index")) is not int or run["index"] != index:
            raise ValueError("Unexpected ABBA order")
        rows, stderr = raw[index]
        result = validate(rows, mode, stderr)
        if result != run.get("summary"):
            raise ValueError("Producer run summary mismatch")
        results.append(result)
    pooled = {mode: {key: median(results[i][key]["median_tokens_s"]
                                  for i, current in enumerate(MODES) if current == mode)
                     for key in WORKLOADS.values()} for mode in ("cpu", "vulkan")}
    if pooled != report.get("summary"):
        raise ValueError("Producer pooled summary mismatch")
    paired = {key: [results[gpu][key]["median_tokens_s"] / results[cpu][key]["median_tokens_s"]
                    for cpu, gpu in ((0, 1), (3, 2))] for key in WORKLOADS.values()}
    return {"scope": "Reported timings and offload logs only; no independent device execution or logit parity",
            "revision": revision, "run_id": str(run_id), "attempt": str(attempt),
            "pooled_tokens_s": pooled, "paired_vulkan_over_cpu": paired,
            "thermal_policy": report.get("thermal_policy", "legacy_80_95"),
            "max_observed_c": hw.peak_temperature(conditions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--run-id", required=True, type=int)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    root = args.directory
    report = json.loads((root / "native.json").read_text(encoding="utf-8"))
    raw = {}
    for index, mode in enumerate(MODES):
        stem = root / f"run-{index}-{mode}"
        raw[index] = (json.loads(stem.with_suffix(".stdout").read_text(encoding="utf-8")),
                      stem.with_suffix(".stderr").read_text(encoding="utf-8", errors="replace"))
    print(json.dumps(audit(report, raw, revision=args.revision, run_id=args.run_id,
                           attempt=args.attempt), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
