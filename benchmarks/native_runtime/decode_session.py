"""Supervise a cache-only Qwen4 GPU target and an OpenVINO NPU draft."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import signal
import stat
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time

from benchmarks import maple_session as runner, model_cache, thinkpad_session as hw
from benchmarks.native_runtime.kernel_session import identity, prepare
from benchmarks.native_runtime.mtp_npu_session import checked_setup
from benchmarks.npu_probe import verified_execution
from benchmarks.tqwen import native_session, session as tqwen, weights
from speculative.qwen4_mtp_inventory import CORE_BYTES


# Exact PLE size in GUI-225's verified native.json. PINS contains rounded sizes.
TABLE_BYTES = 21_760_490_400
ROOT = Path(__file__).resolve().parents[2]
EMISSIONS = 64
PROFILE_STAGES = {"ple", "mixer", "recurrent", "attention", "ffn", "vocabulary"}
MATRIX_KINDS = {str(i) for i in range(70)}
# SHA-256 over the warm-up prediction and 64 greedy emissions, little-endian u32.
# The six-thread native control is a regression check, not a model quality oracle.
CPU_CONTROL_RUN = 52917666105
CPU_CONTROL_SHA256 = "4f54ec757764f23a77599544295e43159188aa1cd235a31c35fa59c71f108343"
# Prior llama-bench Vulkan tg64 with FP16 KV. This is a throughput threshold,
# not a paired control for the current FP32 greedy sequence.
REFERENCE_RUN = 52802251841
REFERENCE_TOK_S = 14.430956782523317


def checkpoint(report):
    core, before = prepare(report, paced_hash=True)
    report["phase"] = "hash-table"
    hw.wait_ready(report)
    digest, _ = weights.PINS[weights.TABLE]
    table = core.parent / digest
    info = table.lstat()
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o400
            or info.st_uid != os.getuid() or info.st_size != TABLE_BYTES):
        raise hw.Deferred("Expected exact private read-only cached PLE table")
    table_before = identity(table)
    with runner.efficiency_cores(report):
        if model_cache.fingerprint(table, lambda: hw.check(report), paced=True) != digest:
            raise ValueError("PLE table hash mismatch")
    if identity(core) != before or identity(table) != table_before:
        raise ValueError("Cached checkpoint changed during verification")
    if sorted(os.sched_getaffinity(0)) != report["benchmark_affinity"]:
        raise hw.Deferred("CPU affinity changed during checkpoint verification")
    report["table"] = {"bytes": TABLE_BYTES, "sha256": digest}
    return {core: before, table: table_before}


@contextmanager
def watch_cancellation():
    # Mark cancellation even during Popen. Raising from a signal handler in
    # that window could skip the group cleanup before proc is assigned.
    cancelled = False

    def mark(signum, frame):
        nonlocal cancelled
        cancelled = True

    def check():
        if cancelled:
            raise RuntimeError("Decode worker cancelled")

    previous = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[signum] = signal.signal(signum, mark)
        yield check
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    check()


def worker(report, python, binary, core, table, output):
    module = "intel_worker" if report.get("target_backend") == "level_zero" else "decode_worker"
    command = [str(python), "-Es", "-m", f"benchmarks.native_runtime.{module}",
               str(binary), str(core), str(table), str(output)]
    env = {"LC_ALL": "C", "PATH": os.defpath, "HOME": str(python.parent.parent),
           "XDG_RUNTIME_DIR": str(python.parent.parent),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "6"}
    # Preserve the job's orphan cleanup marker, never its credentials.
    if "RUNNER_TRACKING_ID" in os.environ:
        env["RUNNER_TRACKING_ID"] = os.environ["RUNNER_TRACKING_ID"]
    hw.wait_ready(report)
    deadline = time.monotonic() + 1200
    with watch_cancellation() as check_cancelled, (output / "decode-worker.stdout").open("xb") as stdout, \
            (output / "decode-worker.stderr").open("xb") as stderr:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                              stdout=stdout, stderr=stderr, start_new_session=True) as proc:
            try:
                while proc.poll() is None:
                    check_cancelled()
                    hw.check(report)
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Decode worker timed out")
                    time.sleep(0.1)
                check_cancelled()
                hw.check(report)
                if proc.returncode:
                    raise RuntimeError(f"Decode worker exited {proc.returncode}")
            finally:
                # The worker also owns the persistent C++ inference subprocess.
                # On a worker crash, its children can still be alive.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def read_result(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 16 * 1024**2:
        raise ValueError("Missing or invalid decode evidence")
    raw = path.read_bytes()
    result = json.loads(raw)
    json.dumps(result, allow_nan=False)
    return result, sha256(raw).hexdigest()


def positive(value):
    return type(value) is int and value > 0


def valid_token(token):
    return type(token) is int and 0 <= token < 248320


def validate_profile(profile, rounds, pairs, budget_ns):
    """The three clocks overlap. Each total must fit inside timed target calls."""
    if (not isinstance(profile, dict) or
            set(profile) != {"positions", "pairs", "stages_ns", "layer_ns", "matrices"} or
            type(profile["positions"]) is not int or profile["positions"] != rounds + pairs or
            type(profile["pairs"]) is not int or profile["pairs"] != pairs):
        raise ValueError("Invalid native batch counts")
    stages, layers = profile["stages_ns"], profile["layer_ns"]
    if (not isinstance(stages, dict) or set(stages) != PROFILE_STAGES or
            not all(map(positive, stages.values())) or sum(stages.values()) > budget_ns or
            not isinstance(layers, list) or len(layers) != 40 or
            not all(map(positive, layers)) or sum(layers) > budget_ns):
        raise ValueError("Invalid native stage or layer profile")
    matrices = profile["matrices"]
    if not isinstance(matrices, dict) or not {"66", "68"} <= set(matrices) <= MATRIX_KINDS:
        raise ValueError("Invalid native matrix kinds")
    total = 0
    for kind, entry in matrices.items():
        if (not isinstance(entry, dict) or set(entry) != {"calls", "pairs", "ns", "packed_bytes"} or
                not all(positive(entry[k]) for k in ("calls", "ns", "packed_bytes")) or
                type(entry["pairs"]) is not int or not 0 <= entry["pairs"] <= entry["calls"] or
                (not pairs and entry["pairs"])):
            raise ValueError("Invalid native matrix profile")
        # Both vocabulary shards are read on every native round. Other
        # projections may add further reads in either execution mode.
        if kind in ("66", "68") and (entry["pairs"] < pairs or
                                    entry["calls"] - entry["pairs"] < rounds - pairs):
            raise ValueError("Invalid native matrix profile")
        total += entry["ns"]
    if total > budget_ns:
        raise ValueError("Matrix durations exceed target calls")


def validate_vulkan_profile(profile, rounds, pairs):
    """Require real Intel integrated GPU work in each timed round."""
    if (not isinstance(profile, dict) or set(profile) != {"positions", "pairs", "vulkan"} or
            type(profile["positions"]) is not int or profile["positions"] != rounds + pairs or
            type(profile["pairs"]) is not int or profile["pairs"] != pairs):
        raise ValueError("Invalid Vulkan batch counts")
    vk = profile["vulkan"]
    if (not isinstance(vk, dict) or set(vk) != {"vendor_id", "device_id", "device_type",
                                               "weight_bytes", "submissions", "dispatches"} or
            not all(map(positive, vk.values())) or vk["vendor_id"] != 0x8086 or
            vk["device_type"] != 1 or vk["device_id"] > 0xffff or
            not 7_000_000_000 <= vk["weight_bytes"] <= CORE_BYTES or
            vk["submissions"] != rounds or vk["dispatches"] < 40 * rounds):
        raise ValueError("Invalid Intel integrated Vulkan execution evidence")


def validate_level_zero_profile(profile, rounds, pairs, native):
    """Validate the pinned single-list graph and its enclosing host timings."""
    if (not isinstance(profile, dict) or set(profile) != {"positions", "pairs", "level_zero"} or
            type(profile["positions"]) is not int or profile["positions"] != rounds + pairs or
            type(profile["pairs"]) is not int or profile["pairs"] != pairs):
        raise ValueError("Invalid Level Zero batch counts")
    gpu = profile["level_zero"]
    required = dict(vendor_id=0x8086, device_id=0x7d51, blocks=40, vocabulary=248320,
                    submissions=rounds, dispatches=1825*rounds)
    if (not isinstance(gpu, dict) or set(gpu) != set(required) | {"weight_bytes", "queue_ns"} or
            any(type(gpu[k]) is not int or gpu[k] != v for k, v in required.items()) or
            type(gpu["weight_bytes"]) is not int or not 7_000_000_000 <= gpu["weight_bytes"] <= 16*1024**3):
        raise ValueError("Invalid Level Zero target evidence")
    times = gpu["queue_ns"]
    if (not isinstance(times, list) or len(times) != rounds or
            any(not positive(t) or t > n for t, n in zip(times, native))):
        raise ValueError("Invalid Level Zero queue durations")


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
    report.update(t3_sha256=digest, t3_summary=summary)


def validate_arm(arm, rounds, pairs, wall_ns, legacy_cpu, level_zero=False):
    first, warm = arm["first_token"], arm["warm_ns"]
    if not valid_token(first) or not positive(warm):
        raise ValueError("Invalid decode warm-up")
    elapsed, rate = arm["elapsed_ns"], arm["tok_s"]
    steps, native = arm["step_ns"], arm["target_ns"]
    for times in (steps, native):
        if not isinstance(times, list) or len(times) != rounds or not all(map(positive, times)):
            raise ValueError("Invalid round timings")
    if (any(t > s for t, s in zip(native, steps)) or not positive(elapsed) or
            not sum(steps) <= elapsed <= wall_ns or type(rate) not in (int, float) or
            not math.isfinite(rate) or not math.isclose(rate, EMISSIONS * 1e9 / elapsed, rel_tol=1e-10)):
        raise ValueError("Invalid wall time or token rate")
    if legacy_cpu:
        validate_profile(arm["profile"], rounds, pairs, sum(native))
    elif level_zero:
        validate_level_zero_profile(arm["profile"], rounds, pairs, native)
    else:
        validate_vulkan_profile(arm["profile"], rounds, pairs)
    return elapsed + warm


def sample_duration(sample, position, token, proposal=None):
    expected = dict(position=position, token=token)
    stages = {"attention_ns"}
    if proposal is not None:
        expected["proposal"] = proposal
        stages.update(("experts_ns", "vocab_ns"))
    if (not isinstance(sample, dict) or set(sample) != set(expected) | stages | {"wall_ns"} or
            any(type(sample[k]) is not int or sample[k] != v for k, v in expected.items())):
        raise ValueError("NPU sample does not match committed prefix")
    if (not positive(sample["wall_ns"]) or not all(positive(sample[k]) for k in stages) or
            sum(sample[k] for k in stages) > sample["wall_ns"]):
        raise ValueError("Invalid NPU stage duration")
    return sample["wall_ns"]


def performance(result):
    """Compute comparisons from validated emissions, never from attempted positions."""
    target, verified = result["target"], result["verified"]
    sequence = struct.pack(f"<{EMISSIONS + 1}I", target["first_token"], *target["tokens"])
    fingerprint = sha256(sequence).hexdigest()
    matches = fingerprint == CPU_CONTROL_SHA256
    proposals, accepted = len(result["proposed"]), result["accepted"]
    return dict(cpu_control_run=CPU_CONTROL_RUN, cpu_control_sha256=CPU_CONTROL_SHA256,
                target_sha256=fingerprint, matches_cpu_control=matches,
                target_tok_s=target["tok_s"], verified_tok_s=verified["tok_s"],
                speedup_vs_target=verified["tok_s"] / target["tok_s"],
                reference_run=REFERENCE_RUN, reference_tok_s=REFERENCE_TOK_S,
                beats_reference=matches and verified["tok_s"] > REFERENCE_TOK_S,
                proposed=proposals, accepted=accepted, rejected=proposals - accepted,
                median_target_ns=median(target["target_ns"]),
                median_pair_ns=median(verified["target_ns"][:proposals]),
                median_proposal_ns=median(s["wall_ns"] for s in result["npu"]["samples"]
                                          if "proposal" in s))


def validate(path, wall_ns, *, legacy_cpu=False, report=None, level_zero=False):
    """Reconstruct the committed prefix, including bonuses and a possible odd tail."""
    result, digest = read_result(path)
    control, control_digest = read_result(path.with_name("target-control.json"))
    expected = dict(seed=248044, kv="fp32", method="batch-two-depth-one")
    if legacy_cpu:
        expected.update(schema_version=2, cpu_threads=6)
    elif level_zero:
        expected.update(schema_version=4, target_backend="level_zero")
        if not positive(result["pack_ns"]):
            raise ValueError("Invalid weight packing duration")
    else:
        expected.update(schema_version=3, target_backend="vulkan")
    if any(type(result[k]) is not type(v) or result[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected decode workload")
    npu = result["npu"]
    devices = npu["execution_devices"]
    if (npu["requested_device"] != "NPU" or devices not in (["NPU"], ["NPU.0"]) or
            not verified_execution("NPU", devices)):
        raise ValueError("NPU execution unverified")
    if not legacy_cpu:
        compiled = npu.get("vocab_compile_ns")
        if (npu.get("vocabulary") != "high-tier-only" or type(npu.get("vocab_rows")) is not int
                or npu["vocab_rows"] != 40960 or not isinstance(compiled, list)
                or len(compiled) != 5 or not all(map(positive, compiled))):
            raise ValueError("Unexpected NPU draft vocabulary")
    target, verified = result["target"], result["verified"]
    proposed = result["proposed"]
    for ids in (target["tokens"], verified["tokens"], proposed):
        if not isinstance(ids, list) or len(ids) > EMISSIONS or not all(map(valid_token, ids)):
            raise ValueError("Invalid decode token evidence")
    if json.dumps(target, sort_keys=True) != json.dumps(control, sort_keys=True):
        raise ValueError("Independent target control mismatch")
    if (len(target["tokens"]) != EMISSIONS or
            any(target[k] != verified[k] for k in ("first_token", "tokens"))):
        raise ValueError("Missing or inconsistent target and verified tokens")

    positions = []
    cursor = 0
    for candidate in proposed:
        if cursor >= EMISSIONS - 1:
            raise ValueError("Proposal past the final pair")
        positions.append(cursor)
        cursor += 2 if candidate == verified["tokens"][cursor] else 1
    if cursor < EMISSIONS - 1:
        raise ValueError("Missing proposals before the single-token tail")
    pairs, tail = len(proposed), EMISSIONS - cursor
    if type(result["accepted"]) is not int or result["accepted"] != cursor - pairs:
        raise ValueError("Wrong acceptance count")
    measured = result["setup_ns"]
    if not positive(measured):
        raise ValueError("Invalid draft setup duration")
    if level_zero:
        measured += result["pack_ns"]
    measured += validate_arm(target, EMISSIONS, 0, wall_ns, legacy_cpu, level_zero)
    measured += validate_arm(verified, pairs + tail, pairs, wall_ns, legacy_cpu, level_zero)
    backend = "level_zero" if level_zero else "vulkan"
    if not legacy_cpu and any(target["profile"][backend][key] != verified["profile"][backend][key]
                              for key in ("device_id", "weight_bytes")):
        raise ValueError("GPU device or resident weights changed between arms")
    if measured > wall_ns:
        raise ValueError("Sequential durations exceed supervisor wall time")

    samples = npu["samples"]
    if not isinstance(samples, list) or len(samples) != cursor:
        raise ValueError("Missing or unexpected NPU samples")
    prefix = [verified["first_token"], *verified["tokens"]]
    for i, pos in enumerate(positions):
        duration = sample_duration(samples[pos], pos, prefix[pos], proposed[i])
        if proposed[i] == prefix[pos + 1]:
            duration += sample_duration(samples[pos + 1], pos + 1, prefix[pos + 1])
        if duration + verified["target_ns"][i] > verified["step_ns"][i]:
            raise ValueError("NPU and target durations exceed the verification round")
    if report is not None and not legacy_cpu:
        report["performance"] = performance(result)
    if level_zero and not performance(result)["matches_cpu_control"]:
        raise ValueError("Level Zero output differs from CPU control")
    return digest, control_digest


def session(report, output, binary_path):
    level_zero = report.get("target_backend") == "level_zero"
    evidence = output / "decode.json"
    if any(os.path.lexists(output / name)
           for name in ("decode.json", "target-control.json", "parity-mismatch.json", "intel-t3.json")):
        raise ValueError("Existing decode evidence")
    expected = os.environ["EXPECTED_BINARY"]
    binary = Path(native_session.verified_binary(binary_path, expected)).absolute()
    report["binary_sha256"] = expected
    binary_before = identity(binary)
    report["device_access"] = hw.device_access()
    if report["device_access"]["npu"] != "read_write":
        raise hw.Deferred("NPU device unavailable")
    if "read_write" not in report["device_access"]["gpu_render_nodes"].values():
        raise hw.Deferred("GPU render node unavailable")
    if level_zero:
        pci = Path("/sys/class/drm/renderD128/device")
        report["pci"] = {k: int((pci / k).read_text().strip(), 16) for k in ("vendor", "device", "revision")}
        if report["pci"] != dict(vendor=0x8086, device=0x7d51, revision=3):
            raise hw.Deferred("Expected ARL-H B0 on renderD128")
    inputs = checkpoint(report)
    core, table = inputs
    inputs[binary] = binary_before
    report["phase"] = "dependencies"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        python = Path(tmp) / "bin/python"
        checked_setup(report, ["uv", "--no-config", "venv", "--managed-python",
                               "--python", "3.12.15", tmp], 120)
        checked_setup(report, ["uv", "--no-config", "pip", "install", "--python", str(python),
                               "--only-binary", ":all:", "--default-index", "https://pypi.org/simple",
                               *hw.PACKAGES], 150)
        if any(identity(path) != before for path, before in inputs.items()):
            raise ValueError("Decode input changed during setup")
        report["mem_available_kib"] = tqwen.available_kib()
        if report["mem_available_kib"] < 14 * 1024**2:
            raise hw.Deferred("Insufficient memory for mapped weights")
        report["phase"] = "decode"
        start = time.monotonic_ns()
        worker(report, python, binary, core, table, output)
        report["worker_wall_ns"] = time.monotonic_ns() - start
        report["phase"] = "verify"
        if any(identity(path) != before for path, before in inputs.items()):
            raise ValueError("Decode input changed during execution")
        if level_zero:
            validate_probe(output / "intel-t3.json", report)
        report["decode_sha256"], report["control_sha256"] = validate(
            evidence, report["worker_wall_ns"], report=report, level_zero=level_zero)
    hw.check(report)


def run(output, binary_path, *, level_zero=False):
    output = output.absolute()
    report = dict(type="bytespec_native_decode", schema_version=4 if level_zero else 3, status="failed",
                  phase="preflight", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  conditions=[], started_utc=hw.now(), **hw.telemetry_policy(),
                  model=weights.MODEL, packages=hw.PACKAGES, requested_device="NPU",
                  target_backend="level_zero" if level_zero else "vulkan", draft_vocabulary="high-tier-only")
    # Reserve the receipt before admission so reusing an output directory
    # cannot silently start another measurement.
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
    print("BYTESPEC_NATIVE_DECODE", report["status"], report["phase"],
          report.get("reason", report.get("error", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[3:] not in ([], ["--level-zero"]):
        raise SystemExit("usage: decode_session OUTPUT BINARY [--level-zero]")
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2]), level_zero=len(sys.argv) == 4))
