"""Check a downloaded ThinkPad Maple ZIP offline and report paired dispersion."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median, stdev
from zipfile import BadZipFile, ZipFile

from benchmarks import maple_session as m
from benchmarks import thinkpad_session as hw


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate JSON key")
    return result


def read_artifact(path, digest):
    """Bind to the digest from Actions before reading the sole data member."""
    limit = 8 * 1024**2
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit and sha256(data).hexdigest() == digest, "Unexpected ZIP size or SHA-256")
    with ZipFile(BytesIO(data)) as archive:
        require(archive.namelist() == ["maple.json"], "Expected only maple.json")
        require(archive.getinfo("maple.json").file_size <= limit, "Oversized report")
        report = json.loads(archive.read("maple.json"), object_pairs_hook=unique_object)
    json.dumps(report, allow_nan=False)
    return report


def timestamp(value):
    dt = datetime.fromisoformat(value)
    require(dt.tzinfo == timezone.utc, "Expected UTC timestamps")
    return dt


def conditions(report, filenames):
    phases = ["preflight", *("fetch-" + name for name in filenames)]
    phases.extend(f"round-{i}-{v}" for i, pair in enumerate(m.PAIRS) for v in pair)
    telemetry = report["schema_version"] == 4
    samples = report["conditions"]
    previous = timestamp(report["started_utc"])
    for sample in samples:
        temp = sample.get("cpu_max_c")
        current = timestamp(sample["utc"])
        require(previous <= current, "Out-of-order observation")
        require(sample.get("ac_online") is True and "cpu_max_c" in sample
                and hw.valid_temperature(temp) and (telemetry or temp is not None and temp < hw.STOP_C),
                "Missing AC or invalid temperature")
        previous = current
    require(previous <= timestamp(report["ended_utc"]), "Observation outside session")
    groups = [(key, list(group)) for key, group in groupby(samples, key=lambda s: s["phase"])]
    require([k for k, _ in groups] == phases, "Incomplete or reordered guard history")
    starts = {}
    for phase, group in groups:
        # Exclude the process exit check and, for downloads, the post-hash check.
        if phase == "preflight":
            candidates = group
        else:
            candidates = group[:-2] if phase.startswith("fetch-") else group[:-1]
        start = next((i for i, s in enumerate(candidates[:7])
                      if telemetry or s["cpu_max_c"] < hw.START_C), None)
        require(start is not None, f"No valid start for {phase}")
        if phase == "preflight":
            require(start == len(group) - 1, "Unexpected extra preflight readings")
        else:
            starts[phase] = {"start_c": group[start]["cpu_max_c"], "cooldown_polls": start,
                             "peak_observed_c": hw.peak_temperature(group[start:])}
    return starts


def dispersion(summary):
    """Use the four paired rounds as observations, keeping AB and BA separate."""
    ratios = summary["paired_tq2_over_tq1"]
    return {
        "sd_round_tokens_per_s": {v: stdev(x) for v, x in summary["round_tokens_per_s"].items()},
        "sd_ratio": stdev(ratios),
        "ratio_by_order": {
            order: median(r for r, pair in zip(ratios, m.PAIRS) if pair[0] == first)
            for order, first in (("AB", m.A), ("BA", m.B))
        },
    }


def audit(report, revision, run_id, attempt):
    version = report["schema_version"]
    require(type(version) is int and version in (1, 2, 3, 4), "Unexpected schema")
    threads = 1 if version >= 3 else 4
    expected = dict(type="maple_cpu", status="ok", phase="complete",
                    git_revision=revision, run_id=run_id, attempt=attempt, flags=m.bench_flags(threads),
                    llama_commit=m.COMMIT, release=m.RELEASE, model_source=m.SOURCE)
    if version == 4:
        hw.require_telemetry_policy(report)
    else:
        require("thermal_policy" not in report, "Unexpected legacy thermal policy")
        expected.update(start_below_c=hw.START_C, stop_at_c=hw.STOP_C)
    require(re.fullmatch("[0-9a-f]{40}", revision) and all(re.fullmatch("[1-9][0-9]*", x)
            for x in (run_id, attempt)), "Invalid Actions identifiers")
    for key, value in expected.items():
        require(type(report[key]) is type(value) and report[key] == value, f"Unexpected {key}")
    affinity = report["affinity"]
    require(isinstance(report["cpu"], str) and "255H" in report["cpu"] and isinstance(affinity, list)
            and all(type(c) is int and c >= 0 for c in affinity)
            and len(set(affinity)) >= threads, "Unexpected CPU or affinity")
    if version >= 2:
        available = report["available_cpus"]
        require(isinstance(available, list) and all(type(c) is int and c >= 0 for c in available)
                and available == sorted(set(available)) and isinstance(report["cpu_atom"], str)
                and affinity == m.efficiency_mask(report["cpu_atom"], available, threads),
                "Unexpected efficiency core allocation")
    else:
        require("cpu_atom" not in report and "available_cpus" not in report, "Mixed schema")
    pins = {"llama.tar.gz": m.ARCHIVE_SHA, **{m.filename(v): h for v, h in m.MODELS.items()}}
    require(report["files"].keys() == pins.keys(), "Unexpected files")
    for name, digest in pins.items():
        item = report["files"][name]
        require(item["sha256"] == digest and type(item["bytes"]) is int and item["bytes"] > 0,
                f"Invalid file metadata for {name}")
    guards = conditions(report, pins)
    summary = m.summarize(report["runs"], threads)
    for run in report["runs"]:
        require(type(run["round"]) is int, "Invalid round index")
        for row in run["raw"]:
            require(row["backends"] == "CPU" and row["devices"] == "auto"
                    and row["gpu_info"] == "", "Unexpected backend")
            require(isinstance(row["samples_ts"], list) and len(row["samples_ts"]) == m.REPEATS,
                    "Missing throughput samples")
            tokens = row["n_prompt"] + row["n_gen"]
            for ns, speed in zip(row["samples_ns"], row["samples_ts"]):
                # llama-bench emits six significant digits in its secondary rate array.
                require(type(speed) in (int, float) and isfinite(speed)
                        and isclose(speed, tokens * 1e9 / ns, rel_tol=5e-6), "Inconsistent timing")
    require(json.dumps(summary, sort_keys=True) == json.dumps(report["summary"], sort_keys=True),
            "Summary disagrees with raw timings")
    return {"git_revision": revision, "run_id": run_id, "attempt": attempt,
            "files": report["files"], "guarded_commands": guards, "affinity": affinity,
            "cpu_atom": report.get("cpu_atom"), "threads": threads,
            "tests": {k: {**v, **dispersion(v)} for k, v in summary.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    for name in ("sha256", "revision", "run-id", "attempt"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        report = read_artifact(args.zip, args.sha256)
        result = audit(report, args.revision, args.run_id, args.attempt)
        print(json.dumps(dict(result, artifact_sha256=args.sha256), indent=2, allow_nan=False))
    except (BadZipFile, OSError, ValueError, TypeError, KeyError, AttributeError,
            ArithmeticError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
