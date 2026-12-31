"""Supervise one private, cache-only Qwen4 CPU target and NPU draft session."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time

from benchmarks import maple_session as runner, model_cache, thinkpad_session as hw
from benchmarks.native_runtime.kernel_session import identity, prepare
from benchmarks.native_runtime.mtp_npu_session import checked_setup
from benchmarks.npu_probe import verified_execution
from benchmarks.tqwen import native_session, session as tqwen, weights


# Exact PLE size in GUI-225's verified native.json. PINS contains rounded sizes.
TABLE_BYTES = 21_760_490_400
ROOT = Path(__file__).resolve().parents[2]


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
    command = [str(python), "-Es", "-m", "benchmarks.native_runtime.decode_worker",
               str(binary), str(core), str(table), str(output)]
    env = {"LC_ALL": "C", "PATH": os.defpath, "HOME": str(python.parent.parent),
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


def validate(path, wall_ns):
    """Verify placement, committed tokens, raw timing and rate denominators."""
    result, digest = read_result(path)
    control, control_digest = read_result(path.with_name("target-control.json"))
    expected = dict(schema_version=1, seed=248044, cpu_threads=6, kv="fp32",
                    method="sequential-depth-one")
    if any(type(result[k]) is not type(v) or result[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected decode workload")
    npu = result["npu"]
    devices = npu["execution_devices"]
    if (npu["requested_device"] != "NPU" or devices not in (["NPU"], ["NPU.0"]) or
            not verified_execution("NPU", devices)):
        raise ValueError("NPU execution unverified")
    target, verified = result["target"], result["verified"]
    proposed = result["proposed"]
    for ids in (target["tokens"], verified["tokens"], proposed):
        if (not isinstance(ids, list) or len(ids) != 64 or
                any(type(i) is not int or not 0 <= i < 248320 for i in ids)):
            raise ValueError("Invalid decode token evidence")
    if json.dumps(target, sort_keys=True) != json.dumps(control, sort_keys=True):
        raise ValueError("Independent target control mismatch")
    if any(target[k] != verified[k] for k in ("first_token", "tokens")):
        raise ValueError("Target and verified tokens differ")
    matches = sum(a == b for a, b in zip(proposed, verified["tokens"]))
    if type(result["accepted"]) is not int or result["accepted"] != matches:
        raise ValueError("Wrong acceptance count")
    measured = result["setup_ns"]
    if type(measured) is not int or measured <= 0:
        raise ValueError("Invalid draft setup duration")
    for arm in (target, verified):
        first, warm = arm["first_token"], arm["warm_ns"]
        if (type(first) is not int or not 0 <= first < 248320 or
                type(warm) is not int or warm <= 0):
            raise ValueError("Invalid decode warm-up")
        elapsed, rate, steps = arm["elapsed_ns"], arm["tok_s"], arm["step_ns"]
        if (not isinstance(steps, list) or len(steps) != 64 or
                any(type(t) is not int or t <= 0 for t in steps) or
                type(elapsed) is not int or not sum(steps) <= elapsed <= wall_ns or
                type(rate) not in (int, float) or not math.isfinite(rate) or
                not math.isclose(rate, 64e9 / elapsed, rel_tol=1e-10)):
            raise ValueError("Invalid wall time or token rate")
        measured += elapsed + warm
    if measured > wall_ns:
        raise ValueError("Sequential durations exceed supervisor wall time")

    samples = npu["samples"]
    if not isinstance(samples, list) or len(samples) != 64:
        raise ValueError("Missing NPU samples")
    token = verified["first_token"]
    for i, sample in enumerate(samples):
        expected_step = dict(position=i, token=token, proposal=proposed[i])
        if any(type(sample[k]) is not int or sample[k] != v for k, v in expected_step.items()):
            raise ValueError("NPU sample does not match committed prefix")
        times = [sample[k] for k in ("attention_ns", "experts_ns", "vocab_ns", "wall_ns")]
        if (any(type(t) is not int or t <= 0 for t in times) or
                not sum(times[:3]) <= times[3] <= verified["step_ns"][i]):
            raise ValueError("Invalid NPU stage duration")
        token = verified["tokens"][i]
    return digest, control_digest


def session(report, output, binary_path):
    evidence = output / "decode.json"
    if os.path.lexists(evidence) or os.path.lexists(output / "target-control.json"):
        raise ValueError("Existing decode evidence")
    expected = os.environ["EXPECTED_BINARY"]
    binary = Path(native_session.verified_binary(binary_path, expected)).absolute()
    report["binary_sha256"] = expected
    binary_before = identity(binary)
    report["device_access"] = hw.device_access()
    if report["device_access"]["npu"] != "read_write":
        raise hw.Deferred("NPU device unavailable")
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
        report["decode_sha256"], report["control_sha256"] = validate(
            evidence, report["worker_wall_ns"])
    hw.check(report)


def run(output, binary_path):
    output = output.absolute()
    report = dict(type="bytespec_native_decode", schema_version=2, status="failed",
                  phase="preflight", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  conditions=[], started_utc=hw.now(), **hw.telemetry_policy(),
                  model=weights.MODEL, packages=hw.PACKAGES, requested_device="NPU")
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
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
