"""Guard a single Intel U27_1 projection experiment on the cached Qwen4 head."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import stat
from statistics import median
import struct
import subprocess
import sys
import tempfile

from benchmarks import thinkpad_session as hw
from benchmarks.native_runtime import intel_weights as weights
from benchmarks.native_runtime.kernel_session import guarded, identity, prepare
from benchmarks.tqwen.native_session import verified_binary

ORDER = ("control", "visa", "visa", "control") * 5
TOLERANCE = 2e-5


def timings(record):
    """Validate the device and one modular GPU tick delta per timed dispatch."""
    fields = {"vendor", "device", "frequency_hz", "timestamp_bits"}
    if (not isinstance(record, dict) or set(record) != fields | {"samples"} or
            any(type(record[k]) is not int for k in fields) or
            record["vendor"] != 0x8086 or record["device"] != 0x7d51):
        raise ValueError("Unexpected Intel GPU identification")
    hz, bits = record["frequency_hz"], record["timestamp_bits"]
    if not 1_000_000 <= hz <= 10_000_000_000 or not 16 <= bits <= 64:
        raise ValueError("Invalid kernel timestamp properties")
    samples = record["samples"]
    if not isinstance(samples, list) or len(samples) != len(ORDER):
        raise ValueError("Expected five ABBA cycles")
    converted = []
    for arm, sample in zip(ORDER, samples):
        if (not isinstance(sample, dict) or set(sample) != {"arm", "ticks", "wall_ns"}
                or sample["arm"] != arm):
            raise ValueError("Unexpected ABBA sample")
        ticks, wall = sample["ticks"], sample["wall_ns"]
        # Do not accept an ambiguous wrap or a device duration exceeding its
        # enclosing wall interval. Allow two clock ticks for quantization.
        if (type(ticks) is not int or type(wall) is not int or not 0 < ticks < 1 << bits
                or not 0 < wall <= 120_000_000_000 or wall * hz >= (1 << bits) * 10**9
                or (ticks - 2) * 10**9 > wall * hz):
            raise ValueError("Invalid GPU or wall duration")
        converted.append(dict(sample, gpu_ns=ticks * 10**9 / hz))
    summary = {}
    for key in ("wall_ns", "gpu_ns"):
        medians = {arm: median(s[key] for s in converted if s["arm"] == arm)
                   for arm in ("control", "visa")}
        summary[key] = dict(median=medians, speedup=medians["control"] / medians["visa"])
    return dict(device={key: record[key] for key in sorted(fields)}, samples=converted,
                summary=summary)


def compare(path, references):
    """Require full control/vISA parity and independent, sampled Q8_0 agreement."""
    size = weights.ROWS * 4
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != size * 2:
        raise ValueError("Unexpected output size or file type")
    data = path.read_bytes()
    control, visa = data[:size], data[size:]
    if len(control) != size or control != visa:
        raise ValueError("Control and vISA projections differ")
    if not all(math.isfinite(v) for v, in struct.iter_unpack("<f", control)):
        raise ValueError("Nonfinite GPU projection")
    expected = {i * (weights.ROWS - 1) // 127 for i in range(128)}
    if set(references) != expected or len(references) != 128:
        raise ValueError("Missing CPU reference rows")
    maximum = 0.0
    for row, reference in references.items():
        value, = struct.unpack_from("<f", control, 4 * row)
        error = abs(value - reference)
        if not math.isfinite(reference) or error > TOLERANCE + TOLERANCE * abs(reference):
            raise ValueError(f"GPU disagreement with CPU at row {row}")
        maximum = max(error, maximum)
    return dict(compared_rows=weights.ROWS, bit_exact=True, cpu_reference_rows=len(references),
                cpu_max_abs_error=maximum, cpu_atol=TOLERANCE, cpu_rtol=TOLERANCE,
                control_sha256=sha256(control).hexdigest(), visa_sha256=sha256(visa).hexdigest())


def pack(core, path, report):
    low, high, scales, x, references = weights.load(core, lambda: hw.check(report))
    blocks = weights.ROWS * weights.BLOCKS
    expected = (64 * blocks, 16 * blocks, 4 * blocks, 4 * weights.WIDTH)
    parts = (low, high, scales, x)
    if tuple(map(len, parts)) != expected:
        raise ValueError("Invalid packed projection geometry")
    digest = sha256()
    with path.open("xb") as stream:
        for part in parts:
            stream.write(part)
            digest.update(part)
    path.chmod(0o400)
    report["input"] = dict(tensor=weights.NAME, kind=66, rows=weights.ROWS, width=weights.WIDTH,
                           packed_weight_bytes=sum(expected[:3]), activation_bytes=expected[3],
                           sha256=digest.hexdigest())
    return references


def session(report, output, binary):
    report["device_access"] = hw.device_access()
    if report["device_access"]["gpu_render_nodes"].get("renderD128") != "read_write":
        raise hw.Deferred("Intel render node unavailable")
    binary_before = identity(binary)
    core, before = prepare(report, paced_hash=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        image = Path(tmp) / "packed.bin"
        results = Path(tmp) / "outputs.bin"
        report["phase"] = "pack"
        references = pack(core, image, report)
        inputs = {core: before, binary: binary_before, image: identity(image)}
        if any(identity(p) != original for p, original in inputs.items()):
            raise ValueError("Projection input changed during packing")
        report["phase"] = "dispatch"
        record = guarded(report, [str(binary), str(image), str(results)], output, "intel-u27")
        report["phase"] = "verify"
        if any(identity(p) != original for p, original in inputs.items()):
            raise ValueError("Projection input changed during execution")
        parity = compare(results, references)
        measurement = timings(record)
        hw.check(report)
        report.update(parity=parity, **measurement)


def run(output, binary_path):
    output = output.absolute()
    report = dict(type="intel_u27_abba", schema_version=1, status="failed", phase="preflight",
                  scope="Single physical output_lo.weight projection, deterministic activation",
                  warmup_excluded=True, prepacking_excluded=True, dispatches_per_sample=1,
                  git_revision=os.environ["GITHUB_SHA"], run_id=os.environ["GITHUB_RUN_ID"],
                  attempt=os.environ["GITHUB_RUN_ATTEMPT"], kernel=platform.release(),
                  conditions=[], started_utc=hw.now(), **hw.telemetry_policy())
    with (output / "intel-u27.json").open("x") as receipt:
        try:
            hw.wait_ready(report)
            expected = os.environ["EXPECTED_BINARY"]
            binary = Path(verified_binary(binary_path, expected)).absolute()
            report["binary_sha256"] = expected
            session(report, output, binary)
            report.update(status="ok", phase="complete")
        except hw.Deferred as exc:
            report.update(status="deferred", reason=str(exc))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError,
                subprocess.SubprocessError) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        report["ended_utc"] = hw.now()
        json.dump(report, receipt, indent=2, allow_nan=False)
    print("BYTESPEC_INTEL_U27", report["status"], report["phase"],
          report.get("summary", report.get("reason", report.get("error"))))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2])))
