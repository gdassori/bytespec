"""Run the recovered six-thread baseline without changing the host configuration."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

from benchmarks import thinkpad_session as hw
from benchmarks.tqwen import native_summary, session as tqwen

MODES = ("cpu", "vulkan", "vulkan", "cpu")
COOLDOWN = 90


def execute(report, command, work, output, timeout):
    """Preserve stdout and stderr even on admission deferral or failure."""
    hw.wait_ready(report)
    env = {"LC_ALL": "C", "PATH": os.defpath, "OMP_NUM_THREADS": "6", "HOME": str(work)}
    start = time.monotonic()
    with output.with_suffix(".stdout").open("xb") as stdout, output.with_suffix(".stderr").open("xb") as stderr:
        with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                              stdout=stdout, stderr=stderr) as proc:
            try:
                while proc.poll() is None:
                    hw.check(report)
                    if time.monotonic() - start > timeout:
                        raise RuntimeError("Benchmark timed out")
                    time.sleep(1)
                hw.check(report)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise RuntimeError(f"Benchmark exited {proc.returncode}")


def verified_binary(path, expected):
    if (not re.fullmatch(r"[0-9a-f]{64}", expected) or not path.is_file() or path.is_symlink()
            or path.stat().st_size > 512 * 1024**2
            or sha256(path.read_bytes()).hexdigest() != expected):
        raise ValueError("Invalid hosted binary")
    path.chmod(0o500)
    return str(path)


def measure(report, output, work, binaries):
    report["cpu"] = tqwen.preflight()
    report["affinity"] = sorted(os.sched_getaffinity(0))
    if len(report["affinity"]) < 6:
        raise hw.Deferred("At least six available CPUs required")
    # AVX-VNNI is required by the explicit target build.
    flags = [set(line.split(":", 1)[1].split()) for line in
             Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")]
    if not flags or not all("avx_vnni" in f for f in flags):
        raise hw.Deferred("AVX-VNNI unavailable")
    device = hw.device_access()
    report["device_access"] = device
    if not any(v == "read_write" for v in device["gpu_render_nodes"].values()):
        raise hw.Deferred("No accessible GPU render device")
    paths = tqwen.link_cached(report, Path.home() / ".cache" / "bytespec" / "models-v1", work)
    report["phase"] = "device-discovery"
    execute(report, [binaries["vulkan"], "--list-devices"], work, output / "devices", 60)
    devices = ((output / "devices.stdout").read_text(errors="replace") +
               (output / "devices.stderr").read_text(errors="replace"))
    if not re.search(r"Vulkan0[^\n]*Intel", devices, flags=re.I):
        raise hw.Deferred("Vulkan0 was not identified as the Intel GPU")
    for i, mode in enumerate(MODES):
        report["phase"] = f"cooldown-{i}"
        until = time.monotonic() + COOLDOWN
        while time.monotonic() < until:
            hw.check(report)
            time.sleep(1)
        report["phase"] = f"benchmark-{i}-{mode}"
        if tqwen.available_kib() < 14 * 1024**2:
            raise hw.Deferred("Insufficient available memory for mapped weights")
        name = f"run-{i}-{mode}"
        command = [binaries[mode], "-m", paths[0], "--ple", paths[1], "-lm", "mmap",
                   "-ngl", "0" if mode == "cpu" else "99",
                   "-dev", "none" if mode == "cpu" else "Vulkan0",
                   "-t", "6", "-p", "64,512", "-n", "64", "-r", "3", "-o", "json", "-v"]
        execute(report, command, work, output / name, 600)
        rows = json.loads((output / name).with_suffix(".stdout").read_text())
        stderr = (output / name).with_suffix(".stderr").read_text(errors="replace")
        result = native_summary.validate(rows, mode, stderr)
        report["runs"].append(dict(mode=mode, index=i, summary=result, command=command))
    report["summary"] = {
        mode: {key: median([sample["summary"][key]["median_tokens_s"]
                           for sample in report["runs"] if sample["mode"] == mode])
               for key in native_summary.WORKLOADS.values()}
        for mode in ("cpu", "vulkan")
    }


def run(output, build):
    report = dict(type="tqwen_native_abba", schema_version=2, status="failed", phase="preflight",
                  git_revision=os.environ["GITHUB_SHA"], run_id=os.environ["GITHUB_RUN_ID"],
                  attempt=os.environ["GITHUB_RUN_ATTEMPT"], kernel=platform.release(),
                  runtime_revision=tqwen.REVISION, conditions=[], files={}, runs=[],
                  started_utc=hw.now(), start_below_c=None, stop_at_c=hw.NATIVE_MAX_C,
                  thermal_policy=hw.NATIVE_THERMAL_POLICY,
                  cooldown_seconds=COOLDOWN)
    try:
        hw.wait_ready(report)
        digests = {mode: os.environ[f"EXPECTED_{mode.upper()}"] for mode in ("cpu", "vulkan")}
        binaries = {mode: verified_binary(build / f"llama-bench-{mode}", digest)
                    for mode, digest in digests.items()}
        report["binary_sha256"] = digests
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            measure(report, output, Path(tmp), binaries)
        report.update(status="ok", phase="complete")
    except hw.Deferred as exc:
        report.update(status="deferred", reason=str(exc))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = hw.now()
    with (output / "native.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print("TQWEN_NATIVE", report["status"], report["phase"], report.get("summary", report.get("reason", report.get("error"))))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
