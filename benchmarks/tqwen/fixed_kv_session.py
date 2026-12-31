"""Compare the separate Vulkan reference with the same job's Intel FP16 replay."""
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
import time

from benchmarks import thinkpad_session as hw
from benchmarks.native_runtime.decode_session import positive, read_result, valid_token
from benchmarks.native_runtime.intel_kv import validate as validate_kv
from benchmarks.tqwen import native_session, session as tqwen


def compare(rows, stderr, prefix, intel, elapsed):
    expected = dict(build_commit="7e92780", n_threads=6, n_gpu_layers=99, devices="Vulkan0",
                    load_mode="mmap", type_k="f16", type_v="f16", n_prompt=0, n_gen=64,
                    n_depth=0, no_kv_offload=False, n_cpu_moe=0, embeddings=False)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Expected one Vulkan workload")
    row = rows[0]
    offload = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", stderr)
    if (any(type(row.get(k)) is not type(v) or row[k] != v for k, v in expected.items()) or
            "Vulkan" not in row["backends"] or "intel" not in row["gpu_info"].lower() or
            not offload or any(a != b or int(a) == 0 for a, b in offload) or
            not isinstance(row["samples_ns"], list) or len(row["samples_ns"]) != 4 or
            not all(map(positive, row["samples_ns"])) or sum(row["samples_ns"]) > elapsed):
        raise ValueError("Invalid Vulkan reference configuration")
    results = [json.loads(line.removeprefix("BYTESPEC_FIXED_KV ")) for line in stderr.splitlines()
               if line.startswith("BYTESPEC_FIXED_KV ")]
    if len(results) != 4:
        raise ValueError("Missing Vulkan reference trials")
    rates, parity = [], []
    for trial, wall in zip(results, row["samples_ns"]):
        if (not isinstance(trial, dict) or set(trial) != {"inputs", "tokens", "first_token", "seed",
                                                          "step_ns", "elapsed_ns", "warm_ns"} or
                not valid_token(trial["seed"]) or trial["seed"] != 248044 or not valid_token(trial["first_token"]) or
                any(not isinstance(trial[k], list) or len(trial[k]) != 64 or not all(map(valid_token, trial[k]))
                    for k in ("inputs", "tokens")) or trial["inputs"] != prefix["inputs"] or
                not isinstance(trial["step_ns"], list) or len(trial["step_ns"]) != 64 or
                not all(map(positive, trial["step_ns"])) or not positive(trial["elapsed_ns"]) or
                not positive(trial["warm_ns"]) or sum(trial["step_ns"]) != trial["elapsed_ns"] or
                trial["warm_ns"] + trial["elapsed_ns"] > wall):
            raise ValueError("Inconsistent fixed prefix or timing")
        ids = [trial["first_token"], *trial["tokens"]]
        same = [v == w for v, w in zip(ids, [prefix["first_token"], *prefix["tokens"]])]
        parity.append(dict(matched=sum(same), first_difference=None if all(same) else same.index(False)))
        rates.append(64e9/trial["elapsed_ns"])
    return dict(method="fixed_inputs", kv="fp16", tok_s=rates, median_tok_s=median(rates),
                intel_tok_s=intel["median_tok_s"]["fp16"], prediction_parity=parity,
                ratio_intel_to_vulkan=intel["median_tok_s"]["fp16"]/median(rates),
                offloaded_layers=int(offload[0][0]))


def measure(output, binary, report):
    receipt, _ = read_result(output / "native-decode.json")
    if (receipt["status"] != "ok" or receipt["phase"] != "complete" or receipt["schema_version"] != 8 or
            any(receipt[k] != report[k] for k in ("git_revision", "run_id", "attempt"))):
        raise ValueError("Expected successful same-job Intel replay")
    reference, _ = read_result(output / "target-0.json")
    saved = receipt["kv_replay"]
    intel = validate_kv(output / "kv.json", reference, 1585)
    if intel != saved:
        raise ValueError("Intel evidence changed")
    fixed, _ = read_result(output / "kv.json")
    binary = native_session.verified_binary(binary.absolute(), report["binary_sha256"])
    report["cpu"] = tqwen.preflight()
    if len(os.sched_getaffinity(0)) < 6 or "avx_vnni" not in Path("/proc/cpuinfo").read_text().split():
        raise hw.Deferred("Expected six available CPUs and AVX-VNNI")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        paths = tqwen.link_cached(report, Path.home() / ".cache" / "bytespec" / "models-v1", Path(tmp))
        if tqwen.available_kib() < 14*1024**2:
            raise hw.Deferred("Insufficient available memory for Vulkan")
        report["phase"] = "reference"
        args = ["-m", paths[0], "--ple", paths[1], "-lm", "mmap", "-ngl", "99", "-dev", "Vulkan0",
                "-ctk", "f16", "-ctv", "f16", "-t", "6", "-p", "0", "-n", "64", "-r", "4", "-o", "json", "-v"]
        report["args"] = args
        start = time.monotonic_ns()
        native_session.execute(report, [binary, *args], Path(tmp), output / "fixed-kv", 600)
        report["wall_ns"] = time.monotonic_ns()-start
    report["phase"] = "verify"
    report["comparison"] = compare(json.loads((output / "fixed-kv.stdout").read_text()),
                                   (output / "fixed-kv.stderr").read_text(errors="replace"),
                                   fixed["trials"][1], intel, report["wall_ns"])
    hw.check(report)


def run(output, binary):
    report = dict(type="fixed_kv_reference", schema_version=1, status="failed", phase="preflight",
                  git_revision=os.environ["GITHUB_SHA"], binary_sha256=os.environ["EXPECTED_REFERENCE"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  files={}, conditions=[], **hw.telemetry_policy(), started_utc=hw.now())
    with (output / "kv-reference.json").open("x") as receipt:
        try:
            hw.wait_ready(report)
            measure(output, binary, report)
            report.update(status="ok", phase="complete")
        except hw.Deferred as exc:
            report.update(status="deferred", reason=str(exc))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        report["ended_utc"] = hw.now()
        json.dump(report, receipt, allow_nan=False, indent=2)
    print("BYTESPEC_KV_REFERENCE", report["status"], report.get("error", report.get("reason", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(run(*(Path(arg).absolute() for arg in sys.argv[1:])))
