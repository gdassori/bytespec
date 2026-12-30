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
    compare = os.environ.get("TQWEN_COMPARE_U27") == "1"
    if report["mem_available_kib"] < (18 if compare else 14) * 1024**2:
        raise hw.Deferred("Need headroom for the core weights, context and file-backed pages")
    env = {"LC_ALL": "C", "PATH": os.defpath, "OMP_NUM_THREADS": "1", "HOME": str(work)}
    command = [str(binary), *paths]
    if compare:
        report.update(type="tqwen_cpu_u27_abba")
        command.append("--compare-u27")
    data = runner.guarded(report, command, work, 600, env)
    if len(data) > 16 * 1024**2:
        raise ValueError("Unexpectedly large trace")
    report["raw"] = json.loads(data)
    analyze = summary.compare_u27 if compare else summary.summarize
    report["summary"] = analyze(report["raw"])
    report["mem_after_kib"] = available_kib()


def evidence(report):
    """Keep per-token wall and U27 timings visible alongside the full artifact."""
    result = report["summary"]
    compact = {k: v for k, v in report.items() if k not in ("conditions", "raw", "summary")}
    conditions = report["conditions"]
    compact.update(checks=len(conditions), ac=all(c["ac_online"] is True for c in conditions),
                   power=sorted({str(c.get("power_profile")) for c in conditions}),
                   first_c=conditions[0]["cpu_max_c"], peak_c=max(c["cpu_max_c"] for c in conditions),
                   load_ns=report["raw"]["load_ns"], prompt_tokens=report["raw"]["prompt_tokens"])
    compact["comparison"] = {k: v for k, v in result.items() if k not in ("stock", "cached")}
    for key in ("stock", "cached"):
        mode = result[key]
        compact[key] = {k: mode[k] for k in ("plain_tokens_s", "mean_plain_ms", "u27_mean_ms",
                                            "u27_by_name_ms", "trace_over_plain")}
        compact[key]["top_ms"] = {row["group"]: row["mean_ms"] for row in mode["by_time"][:8]}
    compact["passes"] = []
    for p in report["raw"]["passes"]:
        data = {k: p[k] for k in ("cached", "trace", "positions", "prefill_ns")}
        tokens = p["tokens"]
        data.update({k: sum(t[k] for t in tokens) for k in ("read_bytes", "majflt", "minflt")})
        data["wall_ns"] = [t["decode_ns"] + t["greedy_ns"] for t in tokens]
        if p["trace"]:
            data["u27_ns"] = [sum(ns for op, fmt, _, ns, *_ in t["ops"]
                                  if op == "MUL_MAT" and fmt.upper() == "U27_1") for t in tokens]
        compact["passes"].append(data)
    return compact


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
    print("TQWEN_PROFILE", report["status"], report["phase"], report.get("reason", report.get("error")))
    if report["status"] != "ok":
        print("Last driver diagnostic", repr(report.get("bench_stderr_tail", "")[-600:]))
    elif report["type"] == "tqwen_cpu_u27_abba":
        print("Profile SHA256", sha256((out / "profile.json").read_bytes()).hexdigest())
        print("U27_EVIDENCE", json.dumps(evidence(report), separators=(",", ":")))
    else:
        print(report["summary"])
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1]), Path(sys.argv[2]), os.environ["EXPECTED_BINARY"]))
