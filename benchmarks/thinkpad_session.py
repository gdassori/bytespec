"""Supervise one bounded, AC-powered ThinkPad session from GitHub Actions."""
from datetime import datetime, timezone
from itertools import combinations
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time

DEVICES = ("CPU", "GPU", "NPU")
PACKAGES = ("openvino==2026.5.1", "numpy==2.5.5", "openvino-telemetry==2026.5.1")
# Historical evidence only. These constants never govern a new session.
START_C, STOP_C = 80, 95
NATIVE_THERMAL_POLICY = "native_hardware_managed"
# Intel 255H product specification, maximum operating temperature.
NATIVE_MAX_C = 110


def telemetry_policy():
    """Identify new reports separately from historical threshold-based sessions."""
    return dict(thermal_policy="cpu_telemetry_only", start_below_c=None, stop_at_c=None)


def require_telemetry_policy(report):
    if any(key not in report or report[key] != value for key, value in telemetry_policy().items()):
        raise ValueError("Unexpected CPU telemetry policy")


def valid_temperature(temp):
    """Match the optional Linux sensor reading, independent of admission."""
    return temp is None or (type(temp) in (int, float) and 0 < temp <= 150)


def peak_temperature(samples):
    return max((s["cpu_max_c"] for s in samples if s["cpu_max_c"] is not None), default=None)


class Deferred(Exception):
    """The host is not currently suitable for measuring contention."""


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def conditions(root=Path("/sys/class")):
    """Collect only power and package temperature, without machine identifiers."""
    mains = [read(p / "online") for p in (root / "power_supply").glob("*")
             if read(p / "type") == "Mains"]
    sensors = [zone / "temp" for zone in (root / "thermal").glob("thermal_zone*")
               if read(zone / "type") == "x86_pkg_temp"]
    for chip in (root / "hwmon").glob("hwmon*"):
        if read(chip / "name") == "coretemp":
            sensors.extend(chip.glob("temp*_input"))
    values = []
    for sensor in sensors:
        raw = read(sensor)
        if raw and raw.isdecimal() and 0 < int(raw) <= 150_000:
            values.append(int(raw) / 1000)
    return {"ac_online": True if "1" in mains else False if "0" in mains else None,
            "cpu_max_c": max(values, default=None),
            "power_profile": read(root / "platform-profile/platform-profile-0/profile")
            or read(root.parent / "firmware/acpi/platform_profile")}


def device_access(root=Path("/dev")):
    """Report only relevant device access and whether group changes reached the job."""
    import grp
    import pwd

    def node(path):
        if not path.exists():
            return "missing"
        return "read_write" if os.access(path, os.R_OK | os.W_OK) else "denied"

    account = pwd.getpwuid(os.getuid())
    try:
        render = grp.getgrnam("render").gr_gid
    except KeyError:
        render = None
    return {
        "npu": node(root / "accel/accel0"),
        "gpu_render_nodes": {p.name: node(p) for p in sorted((root / "dri").glob("renderD*"))},
        "render_in_process": render in {*os.getgroups(), os.getegid()},
        "render_on_login": render in os.getgrouplist(account.pw_name, account.pw_gid),
    }


def check(report):
    sample = conditions()
    report["conditions"].append(dict(sample, phase=report["phase"], utc=now()))
    if sample["ac_online"] is not True:
        raise Deferred("AC offline or unknown")


def wait_ready(report):
    """Check power once. CPU temperatures are observations only."""
    check(report)


def now():
    return datetime.now(timezone.utc).isoformat()


def invoke(report, python, script, path, *args):
    """Poll outside the timed workers and stop on AC loss or timeout."""
    check(report)
    start = time.monotonic()
    with subprocess.Popen([str(python), "benchmarks/" + script, *args,
                           "--output", str(path)]) as process:
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    check(report)
                    if time.monotonic() - start > 150:
                        raise RuntimeError("Benchmark exceeded 150 seconds")
        finally:
            if process.poll() is None:
                process.kill()
    if process.returncode:
        raise RuntimeError(f"{script} exited with {process.returncode}")
    check(report)
    result = json.loads(path.read_bytes())
    if result["status"] != "ok":
        raise RuntimeError(f"Invalid result from {script}")
    return result


def run(report, python, output):
    for device in DEVICES:
        report["phase"] = "probe-" + device
        result = invoke(report, python, "npu_probe.py", output / f"probe-{device}.json",
                        "--device", device, "--width", "256")
        if (result["requested_device"] != device or result["execution_verified"] is not True
                or result["validation_passed"] is not True):
            raise RuntimeError(f"Unverified probe for {device}")
        report["probes"][device] = result["execution_devices"]

    for mode in ("copy", "matmul"):
        report["phase"] = "cooldown-" + mode
        time.sleep(30)
        wait_ready(report)
        report["phase"] = "contention-" + mode
        result = invoke(report, python, "run_contention.py", output / f"contention-{mode}.json",
                        "--devices", *DEVICES, "--cpu-workload", mode,
                        "--width", "4096", "--size-mib", "256", "--rounds", "3",
                        "--seconds", "2", "--seed", str(report["seed"]))
        if result["git_revision"] != report["git_revision"]:
            raise RuntimeError("Unexpected contention revision")
        triple = [row for row in result["observations"] if row["case"] == list(DEVICES)]
        expected = {(i, group) for i in range(3) for n in (1, 2, 3)
                    for group in combinations(DEVICES, n)}
        observations = result["observations"]
        if (len(observations) != len(expected)
                or {(row["round"], tuple(row["case"])) for row in observations} != expected
                or any(row["status"] != "ok" or set(row["workers"]) != set(row["case"])
                       for row in observations)):
            raise RuntimeError("Incomplete or invalid contention run")
        report["median_triple_ratio_to_solo"][mode] = {
            name: median(row["workers"][name]["throughput_ratio_to_solo"] for row in triple)
            for name in DEVICES
        }

    # Sample only after contention so the additional workload cannot preheat the controls.
    report["request_paths"] = {}
    for device in ("CPU", "NPU"):
        report["phase"] = "request-paths-" + device
        wait_ready(report)
        result = invoke(report, python, "npu_calls.py", output / f"calls-{device}.json",
                        "--device", device)
        if (result["git_revision"] != report["git_revision"] or result["requested_device"] != device
                or [row["width"] for row in result["results"]] != [256, 2048]
                or any(len(row["blocks"]) != 32 or not row["execution_devices"]
                       or any(name.split(".")[0] != device for name in row["execution_devices"])
                       for row in result["results"])):
            raise RuntimeError(f"Invalid request-path evidence for {device}")
        report["request_paths"][device] = {
            str(row["width"]): {name: item["median_ratio"] for name, item in row["summary"].items()}
            for row in result["results"]
        }


def session(output):
    report = {
        "schema_version": 2, "type": "thinkpad_session", "status": "failed",
        "git_revision": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"], "event": os.environ["GITHUB_EVENT_NAME"],
        "started_utc": now(), "kernel": platform.release(), "supervisor_python": platform.python_version(),
        **telemetry_policy(),
        "seed": int(os.environ["GITHUB_RUN_ID"]), "phase": "preflight",
        "conditions": [], "probes": {}, "median_triple_ratio_to_solo": {},
        "scope": "Synthetic host requests; CPU copy logical bytes only; no DRAM counters",
    }
    try:
        report["device_access"] = device_access()
        wait_ready(report)
        if report["device_access"]["npu"] != "read_write":
            raise RuntimeError("Runner needs read/write access to /dev/accel/accel0")
        report["phase"] = "dependencies"
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            python = Path(tmp) / "bin/python"
            subprocess.run(["uv", "--no-config", "venv", "--managed-python",
                            "--python", "3.12.15", tmp], check=True, timeout=120)
            report["python"] = subprocess.check_output(
                [str(python), "-I", "-c", "import platform; print(platform.python_version())"],
                text=True, timeout=10).strip()
            subprocess.run(["uv", "--no-config", "pip", "install", "--python", str(python),
                            "--only-binary", ":all:", "--default-index", "https://pypi.org/simple",
                            *PACKAGES], check=True, timeout=150)
            wait_ready(report)
            run(report, python, output)
        report.update(status="ok", phase="complete")
    except Deferred as exc:
        report.update(status="deferred", reason=str(exc))
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = now()
    with (output / "session.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    summary = {k: v for k, v in report.items() if k != "conditions"}
    summary["last_conditions"] = report["conditions"][-1] if report["conditions"] else None
    print("THINKPAD_SESSION " + json.dumps(summary, allow_nan=False))
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as file:
        file.write(f"### ThinkPad session — {report['status']} ({report['phase']})\n\n")
        file.write("Use only complete `ok` sessions for comparisons. See session.json.\n")
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1])))
