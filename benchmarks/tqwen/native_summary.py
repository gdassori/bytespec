"""Validate matched six-thread llama-bench results without importing the runtime."""
import math
import re
from statistics import median

WORKLOADS = {(64, 0): "pp64", (512, 0): "pp512", (0, 64): "tg64"}
REPS = 3
THREADS = 6


def validate(rows, mode, stderr):
    if mode not in ("cpu", "vulkan") or not isinstance(rows, list) or len(rows) != len(WORKLOADS):
        raise ValueError("Unexpected benchmark grid")
    if mode == "vulkan":
        offloads = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", stderr)
        if not offloads or any(int(a) <= 0 or a != b for a, b in offloads):
            raise ValueError("No complete GPU layer offload in the log")
    result = {}
    for row in rows:
        device = "none" if mode == "cpu" else "Vulkan0"
        layers = 0 if mode == "cpu" else 99
        if (row["n_threads"] != THREADS or row["n_gpu_layers"] != layers
                or row["devices"] != device or row["load_mode"] != "mmap"):
            raise ValueError("Mismatched benchmark configuration")
        if mode == "vulkan" and ("Vulkan" not in row["backends"] or "intel" not in row["gpu_info"].lower()):
            raise ValueError("Expected Intel Vulkan device")
        key = WORKLOADS.get((row["n_prompt"], row["n_gen"]))
        if key is None or key in result or row["n_depth"] != 0:
            raise ValueError("Unexpected or duplicate workload")
        samples = row["samples_ns"]
        if len(samples) != REPS or any(type(n) is not int or n <= 0 for n in samples):
            raise ValueError("Invalid raw timing samples")
        rate = [1e9 * (row["n_prompt"] + row["n_gen"]) / ns for ns in samples]
        if not all(math.isfinite(n) for n in rate):
            raise ValueError("Non-finite throughput")
        result[key] = {"samples_ns": samples, "tokens_s": rate, "median_tokens_s": median(rate)}
    return result
