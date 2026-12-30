"""Guard a single cache-only CPU decode profile. Store only measurements and diagnostics."""
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
import tempfile
import time

from benchmarks import maple_session as runner, model_cache, thinkpad_session as hw
from benchmarks.tqwen import summary, weights

REVISION = "7e927804233956317cd350fb9cc5d4f6e2ee5cb4"


def link_cached(report, root, work):
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise hw.Deferred("Private account cache required")
    links = []
    for name, (digest, approx) in weights.PINS.items():
        report["phase"] = "verify-" + name
        hw.wait_ready(report)
        entry, link = root / digest, work / name
        os.link(entry, link, follow_symlinks=False)
        info = link.lstat()
        if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o400
                or info.st_uid != os.getuid() or abs(info.st_size - approx) > 10_000_000):
            raise hw.Deferred("Expected private read-only weights on the same filesystem")
        if model_cache.fingerprint(link, lambda: hw.check(report)) != digest:
            raise ValueError("Wrong model digest")
        report["files"][name] = dict(bytes=info.st_size, sha256=digest, cache="hit")
        links.append(str(link))
    return links


def preflight():
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    name = next(s.split(":", 1)[1].strip() for s in cpuinfo if s.startswith("model name"))
    flags = [set(s.split(":", 1)[1].split()) for s in cpuinfo if s.startswith("flags")]
    if "255H" not in name or not flags or not all({"avx2", "bmi2", "fma", "f16c"} <= f for f in flags):
        raise hw.Deferred("Expected AVX2 Core Ultra 255H")
    return name


def available_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise hw.Deferred("No memory availability reading")


def run(report, work, binary, expected):
    report["cpu"] = preflight()
    if not binary.is_file() or binary.is_symlink() or binary.stat().st_size > 128 * 1024**2:
        raise ValueError("Invalid hosted build")
    actual = sha256(binary.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Hosted build digest mismatch")
    report["binary_sha256"] = actual
    binary.chmod(0o500)
    paths = link_cached(report, Path.home() / ".cache" / "bytespec" / "models-v1", work)
    report["phase"] = "profile"
    time.sleep(15)
    report["mem_available_kib"] = available_kib()
    if report["mem_available_kib"] < 14 * 1024**2:
        raise hw.Deferred("Need headroom for the core weights, context and file-backed pages")
    env = {"LC_ALL": "C", "PATH": os.defpath, "OMP_NUM_THREADS": "1", "HOME": str(work)}
    data = runner.guarded(report, [str(binary), *paths], work, 600, env)
    if len(data) > 16 * 1024**2:
        raise ValueError("Unexpectedly large trace")
    report["raw"] = json.loads(data)
    report["summary"] = summary.summarize(report["raw"])
    report["mem_after_kib"] = available_kib()


def session(out, binary, expected):
    report = dict(type="tqwen_cpu_profile", schema_version=1, git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  kernel=platform.release(), started_utc=hw.now(), conditions=[], files={},
                  start_below_c=hw.START_C, stop_at_c=hw.STOP_C, runtime_revision=REVISION,
                  phase="preflight", status="failed")
    try:
        hw.wait_ready(report)
        with runner.efficiency_cores(report), tempfile.TemporaryDirectory(dir=out) as work:
            if len(report["affinity"]) != 1:
                raise hw.Deferred("Expected a single efficiency core")
            run(report, Path(work), binary, expected)
        report.update(status="ok", phase="complete")
    except (hw.Deferred, FileNotFoundError) as exc:
        report.update(status="deferred", reason=str(exc))
    except (KeyError, TypeError, StopIteration, IndexError, OSError, RuntimeError, ValueError,
            subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    report["ended_utc"] = hw.now()
    with (out / "profile.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("TQWEN_PROFILE", report["status"], report["phase"], report.get("summary", report.get("error")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1]), Path(sys.argv[2]), os.environ["EXPECTED_BINARY"]))
