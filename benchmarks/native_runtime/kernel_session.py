"""Guarded native CPU kernel-only benchmark on the exact cached Qwen4 core."""
import base64
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
from statistics import median
import subprocess
import sys
import time

from benchmarks import maple_session as runner, model_cache, thinkpad_session as hw
from benchmarks.tqwen import native_session, session as tqwen
from speculative.qwen4_mtp_inventory import CORE_BYTES, CORE_SHA256

from benchmarks.native_runtime.kernel_summary import KINDS, MODES, compare_outputs, validate_sample


def guarded(report, command, folder, name, timeout=120):
    hw.wait_ready(report)
    env = {"LC_ALL": "C", "PATH": os.defpath, "HOME": str(folder)}
    begin = time.monotonic()
    with (folder / f"{name}.stdout").open("xb") as stdout, (folder / f"{name}.stderr").open("xb") as stderr:
        with subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                              stdout=stdout, stderr=stderr, start_new_session=True) as proc:
            try:
                while proc.poll() is None:
                    hw.check(report)
                    if time.monotonic() - begin > timeout:
                        raise RuntimeError("Native kernel subprocess timeout")
                    time.sleep(0.1)
                hw.check(report)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            if proc.returncode:
                raise RuntimeError(f"Native kernel subprocess exited {proc.returncode}")
    return json.loads((folder / f"{name}.stdout").read_text())


def identity(path):
    info = path.lstat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def prepare(report, *, paced_hash=False):
    report["cpu"] = tqwen.preflight()
    report["affinity"] = sorted(os.sched_getaffinity(0))
    if len(report["affinity"]) < 6:
        raise hw.Deferred("Six logical CPUs required")
    root = Path.home() / ".cache" / "bytespec" / "models-v1"
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise hw.Deferred("Expected private model cache")
    core = root / CORE_SHA256
    info = core.lstat()
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o400
            or info.st_uid != os.getuid() or info.st_size != CORE_BYTES):
        raise hw.Deferred("Expected exact private read-only cached core")
    before = identity(core)
    report["phase"] = "hash-core"
    with runner.efficiency_cores(report):
        if paced_hash:
            report["hash_profile"] = "sha256-32MiB-50ms"
        if model_cache.fingerprint(core, lambda: hw.check(report), paced=paced_hash) != CORE_SHA256:
            raise ValueError("Core checkpoint hash mismatch")
    report["benchmark_affinity"] = sorted(os.sched_getaffinity(0))
    if len(report["benchmark_affinity"]) < 6:
        raise hw.Deferred("Six logical CPUs required after hash affinity restoration")
    if identity(core) != before:
        raise ValueError("Core changed during hashing")
    report["core"] = {"bytes": CORE_BYTES, "sha256": CORE_SHA256}
    return core, before


def session(report, output, binary):
    core, before = prepare(report)
    report["phase"] = "discover"
    kinds = guarded(report, [binary, str(core), "--list"], output, "kernel-formats")
    if (not isinstance(kinds, list) or not kinds or any(type(k) is not int or k not in KINDS for k in kinds)
            or len(set(kinds)) != len(kinds) or kinds != sorted(kinds)):
        raise ValueError("Invalid or missing real T3 tensor kinds")
    report["kinds"] = kinds
    for kind in kinds:
        geometry = None
        outputs = {}
        samples = []
        for index, mode in enumerate(MODES):
            report["phase"] = f"kernel-{kind}-{index}-{mode}"
            name = f"kernel-{kind}-{index}-{mode}"
            result_path = output / (name + ".bin")
            result = guarded(report, [binary, str(core), str(kind), mode, str(result_path)], output, name)
            observed = validate_sample(result, kind, mode)
            if geometry is not None and observed != geometry:
                raise ValueError("Mismatched matrix between paired samples")
            geometry = observed
            data = result_path.read_bytes()
            if len(data) != geometry["rows"] * 4:
                raise ValueError("Missing or malformed raw projection result")
            result_path.unlink()
            digest = hashlib.sha256(data).hexdigest()
            if mode in outputs and outputs[mode] != data:
                raise ValueError("Non-deterministic same-mode output")
            if mode not in outputs:
                outputs[mode] = data
                # One raw value array per arm is enough to reproduce parity;
                # subsequent arms must have byte-identical results.
                (output / f"kernel-{kind}-{mode}-result.txt").write_bytes(base64.b64encode(data))
            samples.append({**result, "result_sha256": digest})
            report["samples"].append(samples[-1])
            if identity(core) != before:
                raise ValueError("Cached core changed")
        maximum = compare_outputs(outputs["scalar"], outputs["avx2"], geometry["rows"])
        times = {mode: median([v for r in samples if r["mode"] == mode for v in r["seconds"]])
                 for mode in ("scalar", "avx2")}
        report["summary"].append({
            **geometry, "median_seconds": times, "speedup": times["scalar"]/times["avx2"],
            "logical_gb_s": {mode: geometry["packed_bytes"]/times[mode]/1e9 for mode in times},
            "rows_s": {mode: geometry["rows"]/times[mode] for mode in times},
            "compared_rows": geometry["rows"], "max_abs_error": maximum})
    hw.check(report)


def run(output, binary_path):
    report = dict(type="bytespec_native_kernel_abba", schema_version=1, status="failed",
                  scope="real cached Qwen4 packed weights; deterministic activation; kernel only; not LLM tok/s or measured DRAM bandwidth",
                  phase="preflight", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  conditions=[], started_utc=hw.now(), start_below_c=hw.START_C,
                  stop_at_c=hw.STOP_C, samples=[], summary=[])
    try:
        hw.wait_ready(report)
        expected = os.environ["EXPECTED_BINARY"]
        binary = native_session.verified_binary(binary_path, expected)
        report["binary_sha256"] = expected
        session(report, output, binary)
        report.update(status="ok", phase="complete")
    except hw.Deferred as exc:
        report.update(status="deferred", reason=str(exc))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = hw.now()
    with (output / "native-kernel.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print("BYTESPEC_NATIVE_KERNEL", report["status"], report["phase"],
          report.get("reason", report.get("error", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
