"""Run the fixed, paired Maple CPU control on the dedicated ByteSpec runner."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
import time

from benchmarks import model_cache, model_download, maple_repack, thinkpad_session as hw

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13810/llama-b13810-bin-ubuntu-x64.tar.gz"
ARCHIVE_SHA = "b706b790b13ab9320bcfe9e1c6ea9c7d0bd67b9f29d6859cb7fa708b3fa6438d"
COMMIT = "2bbde6cd123cb9e344cb7fe4f58746c7f28a204d"
SOURCE = "https://huggingface.co/deepgrove/maple-preview-GGUF/resolve/main/"
MODELS = {
    "TQ1_0": "54016e4d543bd688829e67103fc85b8396db94b7f8eb3f81fa95884e44393872",
    "TQ2_0": "221f792cc9760d27a34f449b4229e258fa968a63bd4213993e45d9c0bb477a9e",
}
A, B = MODELS
MODEL_BYTES = {A: 4_984_016_416, B: 5_901_782_560}
PAIRS = ((A, B), (B, A)) * 2
THREADS, REPEATS = 1, 2
COOLDOWN_SECONDS = 90
TESTS = {"pp512": (512, 0), "tg128": (0, 128)}


def bench_flags(threads):
    return ["-ngl", "0", "-t", str(threads), "-p", "512", "-n", "128",
            "-b", "512", "-ub", "512", "-r", str(REPEATS), "-o", "json"]


FLAGS = bench_flags(THREADS)


def filename(variant):
    return f"maple-preview-{variant}-head-Q4_K.gguf"


def efficiency_mask(cpu_list, available, threads=THREADS):
    """Use the kernel's hybrid PMU mask, never assume CPU numbers identify core type."""
    atoms = set()
    for item in cpu_list.strip().split(","):
        lo, dash, hi = item.partition("-")
        first, last = int(lo), int(hi) if dash else int(lo)
        if not 0 <= first <= last <= 4095:
            raise ValueError("Invalid cpu_atom range")
        atoms.update(range(first, last + 1))
    eligible = sorted(atoms.intersection(available))
    if len(eligible) < threads:
        raise ValueError("Not enough available efficiency cores")
    # Schema v2 spaced four workers across eight eligible CPUs when possible.
    return eligible[:threads * 2:2] if len(eligible) >= threads * 2 else eligible[:threads]


@contextmanager
def efficiency_cores(report):
    """Restrict this session and its child processes only."""
    original = sorted(os.sched_getaffinity(0))
    cpus = Path("/sys/bus/event_source/devices/cpu_atom/cpus").read_text().strip()
    selected = efficiency_mask(cpus, original)
    report.update(available_cpus=original, cpu_atom=cpus)
    os.sched_setaffinity(0, selected)
    try:
        report["affinity"] = sorted(os.sched_getaffinity(0))
        if report["affinity"] != selected:
            raise RuntimeError("Could not confirm efficiency core affinity")
        yield
    finally:
        os.sched_setaffinity(0, original)


def guarded(report, command, work, timeout, env=None):
    """Supervise only a single curl or llama-bench process, without a shell."""
    hw.wait_ready(report)
    start = time.monotonic()
    with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            while True:
                try:
                    data, errors = proc.communicate(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    hw.check(report)
                    if time.monotonic() - start >= timeout:
                        raise RuntimeError(f"Timed out after {timeout} seconds")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    hw.check(report)
    if proc.returncode:
        if env is not None:
            report["bench_stderr_tail"] = errors[-1000:].decode(errors="replace")
        elif command[0] == "curl":
            report["http_status_codes"] = [int(code) for code in data.split()[:4]
                                           if len(code) == 3 and code.isdigit()]
        raise RuntimeError(f"{Path(command[0]).name} exited with {proc.returncode}")
    return data


def verify(report, path, expected):
    if model_cache.fingerprint(path, lambda: hw.check(report)) != expected:
        raise ValueError(f"Wrong SHA-256 for {path.name}")
    report["files"][path.name] = {"bytes": path.stat().st_size, "sha256": expected}


def paced_repack(report, source, target, size):
    """Break up single-core boost during preparation only. Never pace llama-bench."""
    hw.wait_ready(report)
    start = last = burst = time.monotonic()

    def monitor():
        nonlocal last, burst
        now = time.monotonic()
        if now - last >= 0.5:
            if hw.check(report) >= hw.START_C:
                hw.wait_ready(report)
            last = time.monotonic()
        # Yield for 120 ms after about 40 ms of streaming work. The callback
        # runs between chunks, so the actual duty cycle depends on chunk time.
        if now - burst >= 0.04:
            time.sleep(0.12)
            burst = time.monotonic()
        if time.monotonic() - start > 600:
            raise RuntimeError("Maple repack timed out")

    header = maple_repack.repack(source, target, size, monitor)
    hw.check(report)
    return header


def local_tq2(report, source, target, expected, size, url, invoke, progress):
    """Build from the already verified TQ1 file, outside the timed experiment."""
    header = paced_repack(report, source, target, size)
    progress.update(source=source.name, header_bytes=header, network_header=False)
    if model_cache.fingerprint(target, lambda: hw.check(report)) == expected:
        return
    # Some exporters rewrite metadata. Never parse or execute fetched bytes.
    # A different header is acceptable only if the complete file matches the pin.
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".partial-") as tmp:
        code = invoke(["curl", "-q", "--http1.1", "--retry-all-errors",
                       *model_download.curl_options(header), "--range", f"0-{header-1}",
                       "--write-out", "%{response_code}", "-o", tmp.name, url])
        data = tmp.read(header + 1)
        if code.strip() != b"206" or len(data) != header:
            raise ValueError("Incomplete reference header")
        with target.open("r+b") as dst:
            dst.write(data)
        progress["network_header"] = True


def fetch(report, path, url, expected, maximum, *, model=False, deadline=None, source=None):
    report["phase"] = "fetch-" + path.name
    print(report["phase"], flush=True)

    if model:
        hw.wait_ready(report)
        progress = {}
        report.setdefault("model_transfers", {})[path.name] = progress

        def download(target):
            def invoke(command):
                remaining = 900 if deadline is None else min(900, int(deadline - time.monotonic()))
                if remaining <= 0:
                    raise hw.Deferred("Transfer window exhausted, retaining verified files and partials")
                return guarded(report, command, target.parent, remaining)

            if source is not None:
                local_tq2(report, source, target, expected, maximum, url, invoke, progress)
            else:
                model_download.append_ranges(target, url, maximum, invoke, lambda: hw.check(report), progress)

        outcome = model_cache.materialize(path, expected, maximum, download, lambda: hw.check(report),
                                          resume=source is None, scratch=model_download.SCRATCH)
        if outcome != "hit" and not progress:
            outcome = "recovered"
        report["files"][path.name] = {"bytes": path.stat().st_size, "sha256": expected,
                                      "cache": outcome, "downloaded": bool(progress) and source is None,
                                      "repacked": bool(progress) and source is not None}
        print("Model cache", outcome, path.name, flush=True)
    else:
        guarded(report, ["curl", "-q", *model_download.curl_options(maximum), "-o", path.name, url],
                path.parent, 900)
        verify(report, path, expected)
    print("Verified", path.name, path.stat().st_size, flush=True)


def prepare(report, work):
    if shutil.disk_usage(work).free < 15 * 1024**3:
        raise hw.Deferred("Need at least 15 GiB free on the runner temporary volume")
    archive = work / "llama.tar.gz"
    fetch(report, archive, RELEASE, ARCHIVE_SHA, 25_000_000)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(work / "runtime", filter="data")
    binary, = (work / "runtime").rglob("llama-bench")
    deadline = time.monotonic() + 75 * 60
    for variant, digest in MODELS.items():
        name = filename(variant)
        fetch(report, work / name, SOURCE + name, digest, MODEL_BYTES[variant],
              model=True, deadline=deadline, source=work / filename(A) if variant == B else None)
    return binary


def rates(rows, variant, threads=THREADS):
    """Use the raw integer durations and require the exact two experiment cells."""
    if not isinstance(rows, list) or len(rows) != len(TESTS):
        raise ValueError("Incomplete benchmark output")
    result = {}
    for row, (name, (prompt, generated)) in zip(rows, TESTS.items()):
        expected = dict(model_filename=filename(variant), n_threads=threads, n_gpu_layers=0,
                        n_batch=512, n_ubatch=512, n_prompt=prompt, n_gen=generated, n_depth=0)
        if any(type(row[key]) is not type(v) or row[key] != v for key, v in expected.items()):
            raise ValueError("Unexpected model or benchmark parameters")
        commit = row["build_commit"]
        if not isinstance(commit, str) or len(commit) < 7 or not COMMIT.startswith(commit):
            raise ValueError("Unexpected llama.cpp revision")
        samples = row["samples_ns"]
        if (not isinstance(samples, list) or len(samples) != REPEATS
                or any(type(ns) is not int or ns <= 0 for ns in samples)):
            raise ValueError("Invalid timing sample")
        result[name] = median((prompt + generated) * 1e9 / ns for ns in samples)
    return result


def summarize(runs, threads=THREADS):
    """Pair the two formats within each round before taking the median ratio."""
    plan = [(i, v) for i, order in enumerate(PAIRS) for v in order]
    if [(r["round"], r["variant"]) for r in runs] != plan:
        raise ValueError("Missing, repeated or reordered benchmark")
    cells = {(r["round"], r["variant"]): rates(r["raw"], r["variant"], threads) for r in runs}
    result = {}
    for test in TESTS:
        samples = {v: [cells[i, v][test] for i in range(len(PAIRS))] for v in MODELS}
        ratios = [b / a for a, b in zip(samples[A], samples[B])]
        result[test] = {
            "round_tokens_per_s": samples,
            "median_tokens_per_s": {v: median(x) for v, x in samples.items()},
            "paired_tq2_over_tq1": ratios, "median_ratio": median(ratios),
        }
    return result


def measure(report, binary, work):
    env = {"PATH": os.defpath, "LC_ALL": "C", "LD_LIBRARY_PATH": str(binary.parent),
           "OMP_NUM_THREADS": str(THREADS), "OPENBLAS_NUM_THREADS": "1"}
    for index, order in enumerate(PAIRS):
        for variant in order:
            report["phase"] = f"round-{index}-{variant}"
            print(report["phase"], flush=True)
            # Give the chassis time to cool before the usual start check.
            time.sleep(COOLDOWN_SECONDS)
            command = [str(binary), "-m", filename(variant), *FLAGS]
            data = guarded(report, command, work, 300, env)
            rows = json.loads(data)
            report["runs"].append(dict(round=index, variant=variant, raw=rows))
            rates(rows, variant)
    report["summary"] = summarize(report["runs"])


def session(output):
    report = {
        "schema_version": 3, "type": "maple_cpu", "status": "failed", "phase": "preflight",
        "cooldown_seconds": COOLDOWN_SECONDS,
        "started_utc": hw.now(), "kernel": platform.release(), "flags": FLAGS,
        "git_revision": os.environ["GITHUB_SHA"], "run_id": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"], "llama_commit": COMMIT,
        "release": RELEASE, "model_source": SOURCE, "files": {}, "runs": [], "conditions": [],
        "start_below_c": hw.START_C, "stop_at_c": hw.STOP_C,
    }
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
        report["cpu"] = cpu
        if "255H" not in cpu:
            raise RuntimeError("Expected the 255H")
        hw.wait_ready(report)
        with efficiency_cores(report), tempfile.TemporaryDirectory(dir=output) as tmp:
            work = Path(tmp)
            binary = prepare(report, work)
            measure(report, binary, work)
        report.update(status="ok", phase="complete")
    except (hw.Deferred, model_cache.CacheUnavailable) as exc:
        report.update(status="deferred", reason=str(exc))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, tarfile.TarError,
            StopIteration, subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = hw.now()
    with (output / "maple.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    summary = {k: v for k, v in report.items() if k not in ("conditions", "runs", "bench_stderr_tail")}
    print("MAPLE_SESSION " + json.dumps(summary, allow_nan=False))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1])))
