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
START_C, STOP_C = 70, 95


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


def check(report, *, starting=False):
    sample = conditions()
    report["conditions"].append(dict(sample, phase=report["phase"], utc=now()))
    if sample["ac_online"] is not True:
        raise Deferred("AC offline or unknown")
    temperature = sample["cpu_max_c"]
    if temperature is None:
        raise Deferred("CPU temperature unavailable")
    if temperature >= (START_C if starting else STOP_C):
        raise Deferred("CPU temperature above session threshold")


def now():
    return datetime.now(timezone.utc).isoformat()


def invoke(report, python, script, path, *args):
    """Poll outside the timed workers and stop a hot or unplugged session."""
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
        check(report, starting=True)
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


def session(output):
    report = {
        "schema_version": 1, "type": "thinkpad_session", "status": "failed",
        "git_revision": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"], "event": os.environ["GITHUB_EVENT_NAME"],
        "started_utc": now(), "kernel": platform.release(), "python": platform.python_version(),
        "seed": int(os.environ["GITHUB_RUN_ID"]), "phase": "preflight",
        "conditions": [], "probes": {}, "median_triple_ratio_to_solo": {},
        "scope": "Synthetic host requests; CPU copy logical bytes only; no DRAM counters",
    }
    try:
        check(report, starting=True)
        if not os.access("/dev/accel/accel0", os.R_OK | os.W_OK):
            raise RuntimeError("Runner needs read/write access to /dev/accel/accel0")
        report["phase"] = "dependencies"
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            python = Path(tmp) / "bin/python"
            subprocess.run([sys.executable, "-I", "-m", "venv", tmp],
                           check=True, timeout=60)
            subprocess.run([str(python), "-I", "-m", "pip", "--isolated", "install",
                            "--disable-pip-version-check", "--only-binary=:all:",
                            "--index-url", "https://pypi.org/simple", *PACKAGES],
                           check=True, timeout=150)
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
