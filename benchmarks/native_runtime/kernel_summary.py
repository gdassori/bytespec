"""Offline validation for the native kernel ABBA campaign."""
import math
import struct

from speculative.qwen4_gguf_header import TYPES

MODES = ("scalar", "avx2", "avx2", "scalar")
KINDS = {63, 67, 69}
ROW_CAP = 16384
REPEATS = 5


def validate_sample(sample, kind, mode):
    fields = {"type", "mode", "tensor", "width", "rows", "packed_bytes",
              "threads", "avx2_available", "seconds"}
    if not isinstance(sample, dict) or set(sample) != fields:
        raise ValueError("Invalid kernel sample")
    if (type(sample["type"]) is not int or sample["type"] != kind or kind not in KINDS
            or sample["mode"] != mode or mode not in MODES
            or sample["threads"] != 6 or type(sample["threads"]) is not int
            or sample["avx2_available"] is not True
            or not isinstance(sample["tensor"], str) or not sample["tensor"]
            or len(sample["tensor"]) > 4096):
        raise ValueError("Kernel sample identification mismatch")
    rows, width, size = sample["rows"], sample["width"], sample["packed_bytes"]
    _, elements, block_size = TYPES[kind]
    if (any(type(v) is not int for v in (rows, width, size))
            or not 6 <= rows <= ROW_CAP or not 1 <= width <= 8192
            or width % elements or size != rows * (width // elements) * block_size):
        raise ValueError("Kernel sample geometry mismatch")
    times = sample["seconds"]
    if (not isinstance(times, list) or len(times) != REPEATS
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in times)):
        raise ValueError("Invalid kernel timings")
    return {k: sample[k] for k in ("type", "tensor", "width", "rows", "packed_bytes", "threads")}


def compare_outputs(reference, candidate, rows):
    if len(reference) != len(candidate) or len(reference) != rows * 4:
        raise ValueError("Invalid output size")
    maximum = 0.0
    for (a,), (b,) in zip(struct.iter_unpack("<f", reference), struct.iter_unpack("<f", candidate)):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Nonfinite output")
        error = abs(a - b)
        if error > 1e-6 * (1 + max(abs(a), abs(b))):
            raise ValueError("Scalar and AVX2 results disagree")
        maximum = max(maximum, error)
    return maximum

