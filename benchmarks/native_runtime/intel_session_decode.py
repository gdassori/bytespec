"""Cache-only Intel iGPU greedy decoding with a native vISA target."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
import time

from benchmarks import thinkpad_session as hw
from benchmarks.native_runtime import (
    intel_bottleneck, intel_kv, intel_lookup, intel_mtp_session, intel_oracle, intel_reuse_session, intel_telemetry,
)
from benchmarks.native_runtime.decode_session import (
    CPU_CONTROL_RUN, CPU_CONTROL_SHA256, EMISSIONS, REFERENCE_RUN, REFERENCE_TOK_S,
    checkpoint, positive, read_result, valid_token, worker,
)
from benchmarks.native_runtime.kernel_session import identity
from benchmarks.native_runtime.intel_schedule import ORDER, HALF_ORDER, TRACE_STEPS
from benchmarks.tqwen import native_session, session as tqwen, weights

BASE_DISPATCHES = 1825
PCI = Path("/sys/class/drm/renderD128/device")
RENDER = Path("/dev/dri/renderD128")


def validate_probe(path, report):
    from benchmarks.native_runtime.intel_session import timings

    trial, digest = read_result(path)
    summary = timings(trial["raw"])["summary"]
    expected = dict(rows=4096, width=2048, batch=2, warmups=16, compared=8192, cpu_checked=128,
                    raw_weight_bytes=4096*432, packed_weight_bytes=4096*528)
    hashes = trial["y_sha256"]
    if (any(type(trial[k]) is not int or trial[k] != v for k, v in expected.items()) or
            not isinstance(hashes, list) or len(hashes) != 2 or hashes[0] != hashes[1] or
            not all(re.fullmatch("[0-9a-f]{64}", h) for h in [*hashes, trial["raw_sha256"], trial["x_sha256"]]) or
            not trial["tensor"] or summary != trial["summary"] or
            type(trial["cpu_max_abs_error"]) not in (float, int) or trial["cpu_max_abs_error"] < 0):
        raise ValueError("Invalid T3_2 projection evidence")
    report.update(t3_sha256=digest, t3_summary=summary, frequency_hz=trial["raw"]["frequency_hz"])


def dispatch_counts(routing):
    fields = {"fused_layers", "removed_hadamards", "removed_dispatches", "skipped_groups"}
    if (not isinstance(routing, dict) or set(routing) != fields or
            any(type(v) is not int for v in routing.values())):
        raise ValueError("Invalid route statistics")
    layers, removed = routing["fused_layers"], routing["removed_hadamards"]
    if (not 0 < layers <= 40 or not 0 <= removed <= 3*layers or removed % 3 or
            routing["removed_dispatches"] != 3*layers+removed or
            routing["skipped_groups"] != 2*512*8*layers):
        raise ValueError("Inconsistent expert geometry")
    return {arm: BASE_DISPATCHES-routing["removed_dispatches"] for arm in ("control", "optimized", "half")}


def replay_stats(trace, control, counts, hz, bits, steps):
    """Check per-step conservation and cumulative device and queue budgets."""
    summary, clocks, wall = {}, {}, 0
    modulus = 1 << bits
    for arm in counts:
        replay = trace[arm]
        calls, samples = replay["dispatches"], replay["samples"]
        if (not isinstance(calls, dict) or not all(map(positive, calls.values())) or
                sum(calls.values()) != counts[arm] or calls.get("expert_gate_up", 0) < 40 or
                replay["first_token"] != control["first_token"] or not valid_token(replay["first_token"]) or
                not isinstance(samples, list) or len(samples) != steps):
            raise ValueError("Incomplete GPU replay")
        # Device stamps and host queue calls use different clocks. Require
        # exact per-step conservation of device ticks, then check both time
        # budgets across the full replay, including the gaps between steps.
        elapsed = replay["wall_ns"]
        if not positive(elapsed) or elapsed*hz >= modulus*10**9:
            raise ValueError("Ambiguous GPU replay clock span")
        queue_ns = gpu_ticks = span = 0
        excess = []
        for i, sample in enumerate(samples):
            ticks, duration = sample["ticks"], sample["queue_ns"]
            begin, end = sample["begin_tick"], sample["end_tick"]
            if (not valid_token(sample["token"]) or sample["token"] != control["tokens"][i] or
                    not isinstance(ticks, dict) or set(ticks) != set(calls) or
                    not all(map(positive, ticks.values())) or not positive(duration) or
                    any(type(t) is not int or not 0 <= t < modulus for t in (begin, end)) or
                    sum(ticks.values()) != (end-begin) % modulus):
                raise ValueError("Invalid GPU replay timing or token")
            active = sum(ticks.values())
            if i:
                span += (begin-samples[i-1]["end_tick"]) % modulus
            span += active
            gpu_ticks += active
            queue_ns += duration
            if active*10**9 > duration*hz:
                excess.append(i)
        if (queue_ns > elapsed or span >= modulus or
                (gpu_ticks-2)*10**9 > queue_ns*hz or (span-2)*10**9 > elapsed*hz):
            raise ValueError("Inconsistent GPU replay clock budgets")
        wall += elapsed
        clocks[arm] = dict(wall_ns=elapsed, queue_ns=queue_ns, device_ticks=gpu_ticks,
                           span_ticks=span, nominal_overruns=excess)
        summary[arm] = {key: median(s["ticks"][key] for s in samples)*1e9/hz for key in calls}
    if any(arm["dispatches"] != next(iter(trace.values()))["dispatches"] for arm in trace.values()):
        raise ValueError("Unexpected dispatch changes between GPU replays")
    return summary, clocks, wall


def validate_trace(path, report, control, counts):
    trace, digest = read_result(path)
    if not isinstance(trace, dict) or set(trace) != {"frequency_hz", "timestamp_bits", "control", "optimized"}:
        raise ValueError("Unexpected GPU replay arms")
    hz, bits = trace["frequency_hz"], trace["timestamp_bits"]
    if (not positive(hz) or hz != report["frequency_hz"] or type(bits) is not int or not 16 <= bits <= 64):
        raise ValueError("Unexpected GPU clock")
    names = ("control", "optimized")
    summary, clocks, wall = replay_stats({k: trace[k] for k in names}, control, {k: counts[k] for k in names},
                                         hz, bits, TRACE_STEPS)
    report.update(trace_sha256=digest, timestamp_bits=bits, median_stage_ns=summary, replay_clocks=clocks)
    return wall


def validate_stream(path, report):
    """Report logical read throughput, without inferring DRAM traffic."""
    stream, digest = read_result(path)
    expected = dict(frequency_hz=report["frequency_hz"], timestamp_bits=report["timestamp_bits"],
                    bytes_read=2**28, warmups=4)
    if (not isinstance(stream, dict) or set(stream) != set(expected) | {"ticks", "wall_ns", "checksum_sha256"}
            or any(type(stream[k]) is not int or stream[k] != v for k, v in expected.items())
            or not isinstance(stream["checksum_sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", stream["checksum_sha256"])):
        raise ValueError("Invalid GPU stream evidence")
    hz, modulus = stream["frequency_hz"], 1 << stream["timestamp_bits"]
    ticks, wall = stream["ticks"], stream["wall_ns"]
    if (any(not isinstance(a, list) or len(a) != 11 or not all(map(positive, a)) for a in (ticks, wall))
            or any(t >= modulus or ns*hz >= modulus*10**9 for t, ns in zip(ticks, wall))
            or (sum(ticks)-2)*10**9 > sum(wall)*hz):
        raise ValueError("Inconsistent GPU stream clock budgets")
    size = stream["bytes_read"]
    report["stream_sha256"] = digest
    report["stream"] = dict(stream, logical_gpu_gb_s=size*hz/(median(ticks)*1e9),
                            logical_host_gb_s=size/median(wall))
    return sum(wall)


def _comparison(trials, left, right):
    rates, waits = {}, {}
    for arm in (left, right):
        selected = [trial for trial in trials if trial["arm"] == arm]
        rates[arm] = [trial["tok_s"] for trial in selected]
        waits[arm] = median(t for trial in selected for t in trial["queue_ns"])
    medians = {arm: median(values) for arm, values in rates.items()}
    return dict(tok_s=rates, median_tok_s=medians, median_queue_ns=waits,
                speedup=medians[right]/medians[left])


def validate(path, wall_ns, report):
    result, digest = read_result(path)
    order = ORDER + HALF_ORDER
    expected = dict(schema_version=7, seed=248044, target_backend="level_zero", kv="fp32",
                    method="greedy", vendor_id=0x8086, device_id=0x7d51, blocks=40, vocabulary=248320)
    if (set(result) != set(expected) | {"weight_bytes", "trials", "pack_ns", "routing", "specialization"} or
            any(type(result[k]) is not type(v) or result[k] != v for k, v in expected.items()) or
            not positive(result["weight_bytes"]) or not 7_000_000_000 <= result["weight_bytes"] <= 16*1024**3 or
            not positive(result["pack_ns"]) or not isinstance(result["trials"], list) or
            len(result["trials"]) != len(order)):
        raise ValueError("Unexpected Level Zero workload")
    spec = result["specialization"]
    if (not isinstance(spec, dict) or set(spec) != {"dense66", "wide66", "fp16_inputs"}
            or not all(map(positive, spec.values()))
            or (spec["dense66"], spec["wide66"]) != (201, 211) or spec["fp16_inputs"] > 412):
        raise ValueError("Invalid projection specialization")
    total = result["pack_ns"]
    routing, route_digest = read_result(path.with_name("routing.json"))
    if json.dumps(routing, sort_keys=True) != json.dumps(result["routing"], sort_keys=True):
        raise ValueError("Routing record changed")
    counts = dispatch_counts(routing)
    trials = result["trials"]
    fingerprints, hashes = [], []
    previous_end = report.get("worker_start_ns", 0)
    for i, trial in enumerate(trials):
        arm = order[i]
        if (not isinstance(trial, dict)
                or set(trial) != {"arm", "tokens", "first_token", "step_ns", "queue_ns", "warm_ns",
                                  "start_ns", "elapsed_ns", "tok_s", "submissions", "dispatches"}
                or trial["arm"] != arm):
            raise ValueError("Unexpected trial order")
        copy, checksum = read_result(path.with_name(f"target-{i}.json"))
        hashes.append(checksum)
        if json.dumps(copy, sort_keys=True) != json.dumps(trial, sort_keys=True):
            raise ValueError("Independent target control mismatch")
        tokens, first = trial["tokens"], trial["first_token"]
        if (not valid_token(first) or not isinstance(tokens, list) or
                len(tokens) != EMISSIONS or not all(map(valid_token, tokens))):
            raise ValueError("Invalid target tokens")
        fingerprints.append(sha256(struct.pack(f"<{EMISSIONS+1}I", first, *tokens)).hexdigest())
        steps, waits = trial["step_ns"], trial["queue_ns"]
        elapsed, rate = trial["elapsed_ns"], trial["tok_s"]
        start = trial["start_ns"]
        if (type(trial["submissions"]) is not int or trial["submissions"] != EMISSIONS or
                type(trial["dispatches"]) is not int or trial["dispatches"] != counts[arm]*EMISSIONS or
                any(not isinstance(a, list) or len(a) != EMISSIONS or not all(map(positive, a))
                    for a in (steps, waits)) or any(t > s for t, s in zip(waits, steps)) or
                not positive(start) or start < previous_end or
                not positive(trial["warm_ns"]) or not positive(elapsed) or sum(steps) > elapsed or
                type(rate) not in (float, int) or not math.isclose(rate, EMISSIONS*1e9/elapsed, rel_tol=1e-10)):
            raise ValueError("Invalid Level Zero execution evidence")
        total += elapsed + trial["warm_ns"]
        previous_end = start + elapsed
    report.update(trial_sha256=hashes, decode_sha256=digest, target_sha256=fingerprints)
    if any(h != CPU_CONTROL_SHA256 for arm, h in zip(order, fingerprints) if arm != "half"):
        raise ValueError("Level Zero output differs from CPU control")
    if len({h for arm, h in zip(order, fingerprints) if arm == "half"}) != 1:
        raise ValueError("FP16 activation output is not repeatable")
    total += validate_trace(path.with_name("trace.json"), report, trials[0], counts)
    total += validate_stream(path.with_name("stream.json"), report)
    if total > wall_ns or previous_end - report.get("worker_start_ns", trials[0]["start_ns"]) > wall_ns:
        raise ValueError("Sequential durations exceed supervisor wall time")

    # Keep the optimized controls in the second ABBA block separate from
    # the primary experiment. The hardware may be warmer by this point.
    primary = _comparison(trials[:len(ORDER)], "control", "optimized")
    primary.update(cpu_control_run=CPU_CONTROL_RUN, cpu_control_sha256=CPU_CONTROL_SHA256,
                   reference_run=REFERENCE_RUN, reference_tok_s=REFERENCE_TOK_S,
                   beats_reference=primary["median_tok_s"]["optimized"] > REFERENCE_TOK_S)
    activation = _comparison(trials[len(ORDER):], "optimized", "half")
    half = trials[order.index("half")]
    control_ids = [trials[0]["first_token"], *trials[0]["tokens"]]
    half_ids = [half["first_token"], *half["tokens"]]
    # Index zero is the warm-up prediction, which seeds the timed emissions.
    mismatch = next((dict(index=i, expected=a, actual=b) for i, (a, b)
                     in enumerate(zip(control_ids, half_ids)) if a != b), None)
    activation.update(matches_cpu_control=mismatch is None, first_difference=mismatch)
    if mismatch is not None:
        activation["speedup"] = None
    report.update(routing_sha256=route_digest, routing=routing, specialization=spec,
                  performance=primary, activation=activation)


def validate_kv(output, report):
    reference, _ = read_result(output / "target-0.json")
    previous, _ = read_result(output / f"target-{len(ORDER + HALF_ORDER)-1}.json")
    calls = dispatch_counts(report["routing"])["optimized"]
    details = intel_kv.validate(output / "kv.json", reference, calls,
                                previous_end=previous["start_ns"]+previous["elapsed_ns"])
    report["kv_replay"] = details
    report["kv_greedy"] = intel_kv.validate_greedy(output / "kv-greedy.json", reference, calls,
                                                  details["end_ns"], report["worker_start_ns"] +
                                                  report["worker_wall_ns"])


def session(report, output, binary_path):
    files = [intel_mtp_session.FILE, intel_lookup.FILE, intel_reuse_session.FILE, intel_oracle.FILE, *intel_bottleneck.FILES, "kv.json", "kv-greedy.json", "decode.json",
             "intel-t3.json", "routing.json", "trace.json", "stream.json",
             *(f"target-{i}.json" for i in range(len(ORDER + HALF_ORDER)))]
    if any(os.path.lexists(output / name) for name in files):
        raise ValueError("Existing decode evidence")
    expected = os.environ["EXPECTED_BINARY"]
    binary = Path(native_session.verified_binary(binary_path, expected)).absolute()
    report["binary_sha256"] = expected
    binary_before = identity(binary)
    if not os.access(RENDER, os.R_OK | os.W_OK):
        raise hw.Deferred("Intel render node unavailable")
    report["pci"] = {k: int((PCI / k).read_text().strip(), 16) for k in ("vendor", "device", "revision")}
    if report["pci"] != dict(vendor=0x8086, device=0x7d51, revision=3):
        raise hw.Deferred("Expected ARL-H B0 on renderD128")
    inputs = checkpoint(report)
    core, table = inputs
    inputs[binary] = binary_before
    report["mem_available_kib"] = tqwen.available_kib()
    if report["mem_available_kib"] < 14 * 1024**2:
        raise hw.Deferred("Insufficient memory for GPU weights")
    if any(identity(path) != before for path, before in inputs.items()):
        raise ValueError("Decode input changed during setup")
    report["phase"] = "decode"
    report.update(telemetry=intel_telemetry.summary(), samples=[])

    def observe():
        report["samples"].append(intel_telemetry.sample())

    report["worker_start_ns"] = time.monotonic_ns()
    worker(report, Path(sys.executable), binary, core, table, output, observe=observe)
    report["worker_wall_ns"] = time.monotonic_ns() - report["worker_start_ns"]
    report["phase"] = "verify"
    if any(identity(path) != before for path, before in inputs.items()):
        raise ValueError("Decode input changed during execution")
    validate_probe(output / "intel-t3.json", report)
    validate(output / "decode.json", report["worker_wall_ns"], report)
    validate_kv(output, report)
    report["bottleneck"] = intel_bottleneck.validate(output, report, replay_stats)
    report["oracle4"] = intel_oracle.validate(output, report, replay_stats)
    report["reuse4"] = intel_reuse_session.validate(output, report, replay_stats)
    report["lookup4"] = intel_lookup.validate(output, report)
    report["mtp4"] = intel_mtp_session.validate(output, report, replay_stats)
    hw.check(report)


def run(output, binary_path):
    output = output.absolute()
    report = dict(type="bytespec_intel_decode", schema_version=8, status="failed",
                  phase="preflight", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  conditions=[], started_utc=hw.now(), **hw.telemetry_policy(),
                  model=weights.MODEL, target_backend="level_zero", method="greedy")
    with (output / "native-decode.json").open("x") as receipt:
        try:
            hw.wait_ready(report)
            session(report, output, binary_path)
            report.update(status="ok", phase="complete")
        except hw.Deferred as exc:
            report.update(status="deferred", reason=str(exc))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError,
                StopIteration, subprocess.SubprocessError) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        report["ended_utc"] = hw.now()
        json.dump(report, receipt, allow_nan=False, indent=2)
    print("BYTESPEC_INTEL_DECODE", report["status"], report["phase"],
          report.get("reason", report.get("error", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: intel_session_decode OUTPUT BINARY")
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
