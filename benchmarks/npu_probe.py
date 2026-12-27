"""Strict, synthetic OpenVINO accelerator probe; no implicit CPU fallback."""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEVICE_PATTERN = re.compile(r"(CPU|GPU|NPU)(?:\.\d+)?\Z")
OPTIONAL_PROPERTIES = (
    "FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE", "NPU_DRIVER_VERSION",
    "NPU_DEVICE_TOTAL_MEM_SIZE", "NPU_DEVICE_ALLOC_MEM_SIZE",
)


def device_matches(requested: str, actual: str) -> bool:
    """A generic request permits a numbered instance; an explicit ID is exact."""
    return bool(DEVICE_PATTERN.fullmatch(actual)) and (
        actual == requested or ("." not in requested and actual.startswith(requested + "."))
    )


def verified_execution(requested: str, execution_devices: Any) -> bool:
    if isinstance(execution_devices, str):
        devices = [execution_devices]
    else:
        try:
            devices = list(execution_devices)
        except TypeError:
            return False
    return bool(devices) and all(
        isinstance(dev, str) and device_matches(requested, dev) for dev in devices
    )


def property_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def probe(
    device: str, width: int, warmup: int, repeats: int,
    *, ov: Any = None, np: Any = None,
) -> dict[str, Any]:
    """Compile and run FP16 MatMul, verifying runtime device and numeric output."""
    if not DEVICE_PATTERN.fullmatch(device):
        raise ValueError("Use an explicit CPU, GPU or NPU device, optionally with numeric ID")
    if not 16 <= width <= 4096 or not 0 <= warmup <= 1000 or not 1 <= repeats <= 1000:
        raise ValueError("Invalid probe dimensions or run counts")
    result: dict[str, Any] = {
        "schema_version": 1, "type": "accelerator_probe",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requested_device": device, "kernel": platform.release(),
        "architecture": platform.machine(), "width": width,
        "workload": "synthetic_fp16_matmul_batch1",
        "warmup": warmup, "repeats": repeats, "status": "not_started",
        "execution_verified": False, "validation_passed": False,
        "traffic_metric": "none; no DRAM counters collected",
    }
    try:
        if np is None:
            np = importlib.import_module("numpy")
        if ov is None:
            ov = importlib.import_module("openvino")
    except ImportError as error:
        return {**result, "status": "dependency_missing", "error": str(error)}

    phase = "inventory"
    try:
        result["openvino_version"] = getattr(ov, "__version__", "unknown")
        core = ov.Core()
        devices = [str(x) for x in core.available_devices]
        result["available_devices"] = devices
        if not any(device_matches(device, available) for available in devices):
            return {**result, "status": "device_unavailable"}
        properties: dict[str, Any] = {}
        property_errors: dict[str, str] = {}
        for prop in OPTIONAL_PROPERTIES:
            if prop.startswith("NPU_") and not device.startswith("NPU"):
                continue
            try:
                properties[prop] = property_value(core.get_property(device, prop))
            except Exception as error:
                property_errors[prop] = str(error)
        result["device_properties"] = properties
        result["unsupported_properties"] = property_errors

        phase = "build_graph"
        rng = np.random.default_rng(42)
        weights = rng.uniform(-0.25, 0.25, size=(width, width)).astype(np.float16)
        inputs = rng.uniform(-0.25, 0.25, size=(4, 1, width)).astype(np.float16)
        references = [x.astype(np.float32) @ weights.astype(np.float32) for x in inputs]
        parameter = ov.opset13.parameter([1, width], np.float16, name="input")
        constant = ov.opset13.constant(weights)
        product = ov.opset13.matmul(parameter, constant, False, False)
        model = ov.Model([product], [parameter], "bytespec_fp16_matmul")

        phase = "compile"
        start = time.perf_counter()
        # Explicit device: never use AUTO, MULTI, or HETERO.
        compiled = core.compile_model(model, device)
        result["compile_seconds"] = time.perf_counter() - start
        phase = "verify_execution_device"
        reported = compiled.get_property("EXECUTION_DEVICES")
        reported = [reported] if isinstance(reported, str) else list(reported)
        result["execution_devices"] = [str(x) for x in reported]
        if not verified_execution(device, reported):
            return {**result, "status": "execution_device_unverified"}
        result["execution_verified"] = True

        phase = "infer"
        request = compiled.create_infer_request()
        times: list[float] = []
        maximum_error = 0.0
        for index in range(warmup + repeats):
            slot = index % len(inputs)
            start = time.perf_counter()
            request.infer({0: inputs[slot]})
            elapsed = time.perf_counter() - start
            # Copy outputs after timing; inference is synchronous.
            actual = np.asarray(request.get_output_tensor(0).data, dtype=np.float32)
            expected = references[slot]
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                return {**result, "status": "validation_failed", "reason": "shape or finite check"}
            error = float(np.max(np.abs(actual - expected)))
            maximum_error = max(maximum_error, error)
            if not np.allclose(actual, expected, rtol=0.02, atol=0.025):
                return {**result, "status": "validation_failed", "max_abs_error": error}
            if index >= warmup:
                times.append(elapsed)
        result.update(
            status="ok", validation_passed=True, max_abs_error=maximum_error,
            sample_seconds=times, median_seconds=statistics.median(times),
        )
        return result
    except Exception as error:
        return {**result, "status": "runtime_error", "phase": phase,
                "error_type": type(error).__name__, "error": str(error)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output", type=Path, help="Optional new JSON file")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output already exists")
    try:
        result = probe(args.device, args.width, args.warmup, args.repeat)
    except ValueError as error:
        parser.error(str(error))
    payload = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(payload)
    sys.stdout.write(payload)
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
