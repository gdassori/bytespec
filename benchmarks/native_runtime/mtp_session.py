"""Guarded real checkpoint MTP ingress controls; no target state or proposals."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from benchmarks import thinkpad_session as hw
from benchmarks.tqwen import native_session
from benchmarks.native_runtime.kernel_session import guarded, identity, prepare
from benchmarks.native_runtime.kernel_summary import compare_outputs

TOKENS = (1, 248044)
GEOMETRY = {"embedding": 2048, "hc": 4, "layers": 41, "vocab": 248320,
            "mtp_layer": 40, "rows": 8192}
HIDDEN_SOURCE = "adjacent_checkpoint_embeddings_not_target_state"


def validate(sample, token, mode):
    expected = dict(GEOMETRY, token=token, mode=mode, hidden_source=HIDDEN_SOURCE)
    if not isinstance(sample, dict) or set(sample) != set(expected) | {"seconds"}:
        raise ValueError("Invalid MTP ingress sample")
    for key, value in expected.items():
        if type(sample[key]) is not type(value) or sample[key] != value:
            raise ValueError("Unexpected MTP ingress sample " + key)
    seconds = sample["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid MTP ingress timing")


def session(report, output, binary):
    core, before = prepare(report)
    for token in TOKENS:
        results = {}
        for mode in ("packed", "dense"):
            name = f"mtp-ingress-{token}-{mode}"
            report["phase"] = name
            path = output / (name + ".bin")
            sample = guarded(report, [binary, str(core), "--mtp-ingress", str(token), mode, str(path)],
                             output, name)
            validate(sample, token, mode)
            raw = path.read_bytes()
            if len(raw) != GEOMETRY["rows"] * 4:
                raise ValueError("Missing or malformed MTP output")
            path.unlink()
            (output / (name + "-result.txt")).write_bytes(base64.b64encode(raw))
            report["samples"].append({**sample, "result_sha256": hashlib.sha256(raw).hexdigest()})
            results[mode] = raw
            if identity(core) != before:
                raise ValueError("Cached core changed")
        error = compare_outputs(results["dense"], results["packed"], GEOMETRY["rows"])
        report["summary"].append({"token": token, "compared_rows": GEOMETRY["rows"],
                                  "max_abs_error": error, "bit_exact": results["dense"] == results["packed"]})
    hw.check(report)


def run(output, binary_path):
    report = dict(type="bytespec_native_mtp_ingress", schema_version=1, status="failed",
                  scope="real Qwen4 checkpoint weights and token embeddings; adjacent embeddings as test HC input, NOT target hidden state, proposals, or tok/s",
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
    with (output / "native-mtp-ingress.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print("BYTESPEC_NATIVE_MTP_INGRESS", report["status"], report["phase"],
          report.get("reason", report.get("error", "")))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
