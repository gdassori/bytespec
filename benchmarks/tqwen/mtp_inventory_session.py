"""Guarded read-only diagnostic on the original cached Qwen4 core."""
import json
import os
from pathlib import Path
import stat
import sys

from benchmarks import maple_session as runner, model_cache, thinkpad_session as hw
from benchmarks.tqwen import session as tqwen
from speculative.qwen4_gguf_header import read_directory
from speculative.qwen4_mtp_inventory import CORE_BYTES, CORE_SHA256, PIN, describe_mtp


def inventory(report, root):
    report["cpu"] = tqwen.preflight()
    report["device_access"] = hw.device_access()
    if report["device_access"]["npu"] != "read_write":
        raise hw.Deferred("NPU device not accessible")
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise hw.Deferred("Expected private model cache")
    path = root / CORE_SHA256
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o400
            or info.st_uid != os.getuid() or info.st_size != CORE_BYTES):
        raise hw.Deferred("Expected pinned private read-only core")
    def identity(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    report["phase"] = "hash-core"
    if model_cache.fingerprint(path, lambda: hw.check(report)) != CORE_SHA256:
        raise ValueError("Core checkpoint hash mismatch")
    report["phase"] = "read-directory"
    with path.open("rb") as stream:
        if identity(os.fstat(stream.fileno())) != identity(info):
            raise ValueError("Core changed after verification")
        reader = read_directory(stream, CORE_BYTES, lambda: hw.check(report))
        result = describe_mtp(reader)
        result["architecture_metadata"] = {k: v for k, v in reader.metadata.items()
                                           if k.startswith("qwen4exp.")}
        # Report selected rotation block sizes without copying unrelated tensors.
        rotation = "prism.hadamard."
        result["rotation_metadata"] = {k: reader.metadata[k] for k in (
            rotation + "version", rotation + "block_size", rotation + "transform",
            rotation + "axis", rotation + "sign_mode", rotation + "sign_widths",
            rotation + "tied_output") if k in reader.metadata}
        for direction in ("", "inverse_"):
            names = reader.metadata.get(rotation + direction + "weight_names", [])
            sizes = reader.metadata.get(rotation + direction + "block_sizes", [])
            if sizes and len(sizes) != len(names):
                raise ValueError("Rotation name/size count mismatch")
            selected = {r["name"] for r in result["selected_tensors"]}
            result["rotation_metadata"][direction + "selected_block_sizes"] = {
                name: size for name, size in zip(names, sizes) if name in selected}
        if identity(os.fstat(stream.fileno())) != identity(info):
            raise ValueError("Core changed during inventory")
    if identity(path.lstat()) != identity(info):
        raise ValueError("Core changed during inventory")
    report["core"] = {"bytes": CORE_BYTES, "sha256": CORE_SHA256}
    report["inventory"] = result


def session(output):
    report = dict(type="qwen4_mtp_inventory", schema_version=1, status="failed",
                  phase="preflight", git_revision=os.environ["GITHUB_SHA"],
                  run_id=os.environ["GITHUB_RUN_ID"], attempt=os.environ["GITHUB_RUN_ATTEMPT"],
                  conditions=[], started_utc=hw.now(), start_below_c=hw.START_C,
                  stop_at_c=hw.STOP_C, runtime_type_layout_revision=PIN,
                  scope="read-only metadata; no model inference or throughput")
    try:
        hw.wait_ready(report)
        with runner.efficiency_cores(report):
            inventory(report, Path.home() / ".cache" / "bytespec" / "models-v1")
        hw.check(report)
        report.update(status="ok", phase="complete")
    except hw.Deferred as exc:
        report.update(status="deferred", reason=str(exc))
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["ended_utc"] = hw.now()
    with (output / "mtp-inventory.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print("QWEN4_MTP_INVENTORY", report["status"], report["phase"],
          report.get("reason", report.get("error", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(session(Path(sys.argv[1])))
