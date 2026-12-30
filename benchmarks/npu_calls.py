"""Measure protected, serial OpenVINO request paths and process CPU accounting."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import time

if __package__:
    from .npu_probe import verified_execution
else:
    from npu_probe import verified_execution


MODES = ("mapping", "shared_output", "request_tensors", "async_wait")
# Balanced first-order carryover and position across each set of four rounds.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ROUNDS, CALLS, WARMUP = 8, 16, 4
WIDTHS = (256, 2048)


def usage(before, after):
    """Aggregate all threads of this process, excluding other processes."""
    return {
        "user_cpu_us": round(1e6 * (after.ru_utime - before.ru_utime)),
        "system_cpu_us": round(1e6 * (after.ru_stime - before.ru_stime)),
        "voluntary_switches": after.ru_nvcsw - before.ru_nvcsw,
        "involuntary_switches": after.ru_nivcsw - before.ru_nivcsw,
        "minor_faults": after.ru_minflt - before.ru_minflt,
        "major_faults": after.ru_majflt - before.ru_majflt,
    }


def invoke(request, mode, source, destination, tensor, np):
    if mode == "mapping":
        request.infer({0: source})
    elif mode == "shared_output":
        request.infer({0: source}, share_outputs=True)
    else:
        np.copyto(tensor, source)
        if mode == "request_tensors":
            request.infer(share_outputs=True)
        elif mode == "async_wait":
            request.start_async()
            request.wait()
        else:
            raise ValueError("Unknown request path")
    # Consume before the next request can overwrite a shared result.
    result = request.get_output_tensor(0).data
    if result.shape != destination.shape or result.dtype != destination.dtype:
        raise ValueError("Unexpected output tensor shape or dtype")
    np.copyto(destination, result)


def run_block(request, mode, inputs, expected, np):
    tensor = request.get_input_tensor(0).data
    outputs = np.empty_like(inputs)
    outputs.fill(0)  # Fault in destination pages outside the measured block.
    samples = []
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter_ns()
    for source, destination in zip(inputs, outputs):
        tick = time.perf_counter_ns()
        invoke(request, mode, source, destination, tensor, np)
        samples.append(time.perf_counter_ns() - tick)
    elapsed = time.perf_counter_ns() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    actual = outputs.astype(np.float32)
    if not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=0.02, atol=0.025):
        raise ValueError(f"Invalid numerical output for {mode}")
    return dict(mode=mode, request_ns=samples, block_wall_ns=elapsed,
                max_abs_error=float(np.max(np.abs(actual - expected))), **usage(before, after))


def summarize(blocks):
    expected = [(i, MODES[k]) for i in range(ROUNDS) for k in ORDERS[i % len(ORDERS)]]
    if [(b["round"], b["mode"]) for b in blocks] != expected:
        raise ValueError("Incomplete or unbalanced request blocks")
    grouped = {mode: [] for mode in MODES}
    for block in blocks:
        samples = block["request_ns"]
        if len(samples) != CALLS or any(type(n) is not int or n <= 0 for n in samples):
            raise ValueError("Invalid request duration")
        grouped[block["mode"]].append(median(samples))
    base = grouped["mapping"]
    result = {}
    for mode, values in grouped.items():
        ratios = [a / b for a, b in zip(base, values)]
        result[mode] = {"median_request_ns": median(values),
                        "paired_mapping_over_mode": ratios, "median_ratio": median(ratios)}
    return result


def experiment(core, ov, np, device, width):
    rng = np.random.default_rng(220 + width)
    weights = rng.uniform(-0.25, 0.25, (width, width)).astype(np.float16)
    inputs = rng.uniform(-0.25, 0.25, (ROUNDS, CALLS, 1, width)).astype(np.float16)
    reference = (inputs.reshape(-1, width).astype(np.float32) @ weights.astype(np.float32)).reshape(inputs.shape)
    param = ov.opset13.parameter([1, width], np.float16, name="input")
    product = ov.opset13.matmul(param, ov.opset13.constant(weights), False, False)
    compiled = core.compile_model(ov.Model([product], [param]), device, {"PERFORMANCE_HINT": "LATENCY"})
    reported = compiled.get_property("EXECUTION_DEVICES")
    devices = [reported] if isinstance(reported, str) else list(reported)
    if not verified_execution(device, devices):
        raise ValueError(f"Unexpected execution devices {devices}")
    request = compiled.create_infer_request()
    for mode in MODES:
        run_block(request, mode, inputs[0, :WARMUP], reference[0, :WARMUP], np)
    blocks = []
    for i in range(ROUNDS):
        for k in ORDERS[i % len(ORDERS)]:
            block = run_block(request, MODES[k], inputs[i], reference[i], np)
            blocks.append(dict(round=i, **block))
    return dict(width=width, execution_devices=devices, blocks=blocks, summary=summarize(blocks))


def main():
    import numpy as np
    import openvino as ov

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["NPU", "CPU"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(schema_version=1, type="openvino_request_paths", status="failed",
                  git_revision=os.environ.get("GITHUB_SHA"), requested_device=args.device,
                  kernel=platform.release(), openvino_version=ov.__version__, numpy_version=np.__version__,
                  warmup_per_mode=WARMUP, calls_per_block=CALLS, rounds=ROUNDS, results=[],
                  scope="Synthetic FP16 MatMul. Process CPU and host latency only. No mitigation attribution.")
    try:
        core = ov.Core()
        report["device_name"] = str(core.get_property(args.device, "FULL_DEVICE_NAME"))
        for width in WIDTHS:
            report["results"].append(experiment(core, ov, np, args.device, width))
        report["status"] = "ok"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    with args.output.open("x") as file:
        json.dump(report, file, allow_nan=False)
    print("REQUEST_PATHS", report["status"], args.device, report.get("error", ""))
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
