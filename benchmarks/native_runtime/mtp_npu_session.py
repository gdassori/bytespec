"""Guard a single Python-only Qwen4 MTP front diagnostic on the Intel NPU."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time

from benchmarks import thinkpad_session as hw
from benchmarks.native_runtime.kernel_session import guarded, identity, prepare
from benchmarks.native_runtime.mtp_npu_worker import (
    MAX_RELATIVE_L2, MAX_SCALED_ERROR, OUTPUTS, REPEATS, TOKENS,
)
from benchmarks.npu_probe import verified_execution


def checked_setup(report, args, timeout):
    hw.wait_ready(report)
    start = time.monotonic()
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, start_new_session=True) as proc:
        try:
            while proc.poll() is None:
                hw.check(report)
                if time.monotonic() - start > timeout:
                    raise RuntimeError("Environment setup timeout")
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        hw.check(report)
        if proc.returncode:
            raise RuntimeError(f"Environment setup exited {proc.returncode}")


def validate(output, result):
    """Recalculate acceptance from the actual raw outputs in the supervisor."""
    if not verified_execution("NPU", result["execution_devices"]):
        raise ValueError("NPU placement unverified")
    if [s["token"] for s in result["samples"]] != list(TOKENS):
        raise ValueError("Incomplete token set")
    for sample in result["samples"]:
        times = sample["infer_ns"]
        if len(times) != REPEATS or any(type(t) is not int or t <= 0 for t in times):
            raise ValueError("Invalid request timings")
        if set(sample["errors"]) != set(OUTPUTS) or set(sample["hashes"]) != set(OUTPUTS):
            raise ValueError("Incomplete block-40 evidence")
        for name, count in OUTPUTS.items():
            arrays = []
            for device in ("cpu", "npu"):
                path = output / f"front-{sample['token']}-{name}-{device}.txt"
                data = base64.b64decode(path.read_bytes(), validate=True)
                if (len(data) != count*4 or
                        hashlib.sha256(data).hexdigest() != sample["hashes"][name][device]):
                    raise ValueError("Invalid raw output digest or length")
                values = struct.unpack(f"<{count}f", data)
                if not all(map(math.isfinite, values)):
                    raise ValueError("Nonfinite output")
                arrays.append(values)
            ref, actual = arrays
            delta = [a-b for a, b in zip(ref, actual)]
            scale = max(map(abs, ref))
            if not scale:
                raise ValueError("Degenerate CPU reference")
            relative = math.sqrt(math.fsum(x*x for x in delta) / math.fsum(x*x for x in ref))
            maximum = max(map(abs, delta))
            error = sample["errors"][name]
            if (error["passed"] is not True or relative > MAX_RELATIVE_L2 or
                    maximum > MAX_SCALED_ERROR*scale or
                    not math.isclose(relative, error["relative_l2"], rel_tol=1e-10, abs_tol=1e-12) or
                    maximum != error["max_abs_error"] or scale != error["reference_peak"]):
                raise ValueError(f"NPU numerical control failed for {name}")


def session(report, output):
    report["device_access"] = hw.device_access()
    if report["device_access"]["npu"] != "read_write":
        raise hw.Deferred("NPU device unavailable")
    core, before = prepare(report, paced_hash=True)
    report["phase"] = "dependencies"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        python = Path(tmp) / "bin/python"
        checked_setup(report, ["uv", "--no-config", "venv", "--managed-python",
                               "--python", "3.12.15", tmp], 120)
        checked_setup(report, ["uv", "--no-config", "pip", "install", "--python", str(python),
                               "--only-binary", ":all:", "--default-index", "https://pypi.org/simple",
                               *hw.PACKAGES], 150)
        if identity(core) != before:
            raise ValueError("Core changed during setup")
        report["phase"] = "npu-front"
        worker = Path(__file__).resolve().with_name("mtp_npu_worker.py")
        result = guarded(report, [str(python), "-I", str(worker), str(core)],
                         output, "mtp-npu-worker", timeout=180)
        report["result"] = result
        validate(output, result)
        if identity(core) != before:
            raise ValueError("Core changed during execution")
    hw.check(report)


def run(output):
    report = dict(type="qwen4_mtp_npu_front", schema_version=2, status="failed",
                  requested_device="NPU", phase="preflight", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  conditions=[], started_utc=hw.now(), **hw.telemetry_policy(),
                  scope="Trained Qwen4 layer 40 ingress, HC and pre-RoPE Q/K/V with raw gate. Adjacent token "
                        "embeddings as control residuals. No target state, proposal or tok/s.")
    try:
        hw.wait_ready(report)
        session(report, output)
        report.update(status="ok", phase="complete")
    except hw.Deferred as exc:
        report.update(status="deferred", reason=str(exc))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = hw.now()
    with (output / "mtp-npu-front.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print("BYTESPEC_MTP_NPU", report["status"], report["phase"],
          report.get("reason", report.get("error", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1])))
