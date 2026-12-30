"""Stage only the fixed T-Qwen4 9.8 GB and Q8_0 text pair on the ThinkPad."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from benchmarks import maple_session as runner, model_cache, model_download, thinkpad_session as hw

MODEL = "TernaryNet/T-Qwen4-35B-A3B-GGUF"
CORE, TABLE = (f"T-Qwen4-35B-A3B-9.8GB-0000{i}-of-00002.gguf" for i in [1, 2])
PINS = {
    CORE: ("d175eb2e45806fc09daa81bba28b6c91bf854e6ecc4f58b9285d25f68bb2dfef", 11_050_000_000),
    TABLE: ("01c2943116acf0c179a65b781fd56832534a88a1e9333120d0d8e4fda12a3719", 21_760_000_000),
}


def sizes(data):
    """Accept exact LFS lengths only for the two pinned objects, within published size bounds."""
    if not re.fullmatch("[0-9a-f]{40}", data["sha"]):
        raise ValueError("Invalid model revision")
    result = {}
    for obj in data["siblings"]:
        name = obj["rfilename"]
        if name not in PINS:
            continue
        digest, approx = PINS[name]
        size = obj["size"]
        lfs = obj["lfs"]
        if (type(size) is not int or abs(size - approx) > 10_000_000
                or size != lfs["size"] or lfs["sha256"] != digest or name in result):
            raise ValueError("Wrong or duplicate pinned model entry")
        result[name] = size
    if result.keys() != PINS.keys():
        raise ValueError("Incomplete model metadata")
    return result


def stage(report, work):
    report["phase"] = "metadata"
    command = ["curl", "-q", *model_download.curl_options(1024**2),
               f"https://huggingface.co/api/models/{MODEL}?blobs=true"]
    data = json.loads(runner.guarded(report, command, work, 90))
    lengths = sizes(data)
    report.update(model_revision=data["sha"], lengths=lengths)
    base = f"https://huggingface.co/{MODEL}/resolve/{data['sha']}/"
    root = Path.home() / ".cache" / "bytespec" / "models-v1"
    with model_cache.locked(root):
        missing = sum(lengths[name] for name, (key, _) in PINS.items() if not (root / key).exists())
        if (root.stat().st_dev != work.stat().st_dev or
                shutil.disk_usage(root).free < missing + model_cache.RESERVE + model_download.SCRATCH):
            raise hw.Deferred("Need space on the same volume for weights, transfer scratch and reserve")
    deadline = time.monotonic() + 140 * 60
    for name, (digest, _) in PINS.items():
        runner.fetch(report, work / name, base + name, digest, lengths[name], model=True, deadline=deadline)
        if (work / name).stat().st_nlink < 2:
            raise ValueError("Expected an active cache link")
    hw.check(report)


def session(out):
    report = dict(type="tqwen_cache", schema_version=1, git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  started_utc=hw.now(), conditions=[], files={}, phase="preflight", status="failed",
                  start_below_c=hw.START_C, stop_at_c=hw.STOP_C, model=MODEL)
    try:
        hw.wait_ready(report)
        with runner.efficiency_cores(report), tempfile.TemporaryDirectory(dir=out) as work:
            stage(report, Path(work))
        report.update(status="ok", phase="complete")
    except (hw.Deferred, model_cache.CacheUnavailable) as exc:
        report.update(status="deferred", reason=str(exc))
    except (KeyError, ValueError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    report["ended_utc"] = hw.now()
    with (out / "cache.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("TQWEN_CACHE", report["status"], report["phase"], report.get("reason", report.get("error")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1])))
