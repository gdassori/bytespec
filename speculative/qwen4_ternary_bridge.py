"""Exact decoded-weight bridge for TernaryNet T3_1/T3_2/T3_3.

The source layout is pinned to TernaryNet/llama.cpp
7e927804233956317cd350fb9cc5d4f6e2ee5cb4. Output Q4_0 when the scales
are exactly representable in FP16; otherwise preserve int8 codes and
FP32 scales for a decompression graph. Neither path claims NPU coverage
or equivalence of the complete quantized model.
"""
from __future__ import annotations

_FORMATS = {"T3_1": (28, 128, 128), "T3_2": (108, 512, 128),
            "T3_3": (30, 128, 64)}


def _trit_layout(np):
    # Map the four interleaved groups of 32 weights to packed byte/digit.
    offsets, digits = [], []
    for c in range(4):
        for i in range(8):
            for k in range(4):
                if i < 5:
                    b, j = 2 + 4 * c + k, i
                elif i < 7:
                    b, j = 18 + 2 * c + i - 5, k
                elif k < 2:
                    b, j = 18 + 2 * c + k, 4
                else:
                    b, j = c // 2, 2 * (c % 2) + k - 2
                offsets.append(b)
                digits.append(j)
    return np.asarray(offsets), np.asarray([3 ** j for j in digits], np.uint16)


def decode_groups(raw, fmt):
    """Decode one or more complete packed rows to integer codes and FP32 scales.

    Accept uint8 arrays [rows, packed_bytes_per_row], without flattening across
    row boundaries. Return codes [rows, groups, group_width] and scales
    [rows, groups]. Use bounded row chunks for actual multi-GB tensors.
    """
    import numpy as np

    if fmt not in _FORMATS:
        raise ValueError("Unsupported TernaryNet format")
    size, width, group = _FORMATS[fmt]
    raw = np.asarray(raw)
    if raw.dtype != np.uint8 or raw.ndim != 2 or not raw.shape[0] or not raw.shape[1]:
        raise ValueError("Expected nonempty packed uint8 rows")
    if raw.shape[1] % size:
        raise ValueError("Partial ternary block in row")
    rows, n = raw.shape[0], raw.shape[1] // size
    blocks = np.ascontiguousarray(raw).reshape(rows, n, size)
    offsets, powers = _trit_layout(np)

    if fmt == "T3_2":
        # Each 512-weight block stores four grid codes, then all qh and qs.
        grid = np.array([0.] + [2. ** ((k - 328) / 32) for k in range(1, 256)],
                        dtype=np.float32)
        scales = grid[blocks[..., :4]]
        packed = np.concatenate((
            blocks[..., 4:12].reshape(rows, n, 4, 2),
            blocks[..., 12:].reshape(rows, n, 4, 24)), axis=-1)
    else:
        nscale = width // group
        scales = np.ascontiguousarray(blocks[..., :2 * nscale]).view("<f2").astype(np.float32)
        packed = blocks[..., 2 * nscale:][:, :, None, :]

    trits = (((packed[..., offsets].astype(np.uint16) * powers) & 255) * 3) >> 8
    codes = (trits.astype(np.int8) - 1).reshape(rows, -1, group)
    scales = scales.reshape(rows, -1)
    if scales.shape != codes.shape[:2] or not np.isfinite(scales).all():
        raise ValueError("Invalid ternary scale geometry or values")
    return codes, scales


def iter_tensor_groups(tensor, *, rows_per_chunk=64):
    """Adapt a pinned GGUF ReaderTensor (including expert stacks) by row.

    Yields (flat row start, codes, scales), preserving GGML's innermost
    dimension and expert ordering. No whole-tensor dequantization.
    """
    import math
    import numpy as np

    fmt = tensor.tensor_type.name
    if fmt not in _FORMATS:
        raise ValueError("Unsupported TernaryNet format")
    if type(rows_per_chunk) is not int or rows_per_chunk < 1:
        raise ValueError("Invalid rows per chunk")
    dims = tuple(int(x) for x in tensor.shape)
    size, width, _ = _FORMATS[fmt]
    if not dims or any(d < 1 for d in dims) or dims[0] % width:
        raise ValueError("Invalid GGML tensor geometry")
    rows = math.prod(dims[1:])
    row_bytes = dims[0] // width * size
    raw = np.asarray(tensor.data)
    if (raw.dtype != np.uint8 or not raw.flags.c_contiguous
            or raw.shape != (*reversed(dims[1:]), row_bytes)):
        raise ValueError("Packed tensor data does not match GGML dimensions")
    raw = raw.reshape(rows, row_bytes)
    for start in range(0, rows, rows_per_chunk):
        codes, scales = decode_groups(raw[start:start + rows_per_chunk], fmt)
        yield start, codes, scales


def _validated_groups(codes, scales):
    import numpy as np
    codes, scales = np.asarray(codes), np.asarray(scales)
    if (codes.ndim != 3 or not all(codes.shape) or codes.dtype != np.int8
            or codes.shape[-1] not in (64, 128) or scales.shape != codes.shape[:2]
            or scales.dtype != np.float32 or not np.isfinite(scales).all()
            or np.any(codes < -1) or np.any(codes > 1)):
        raise ValueError("Invalid ternary code/scale tensors")
    return codes, scales


def dense_f32(codes, scales):
    """Numerically exact decoded weight matrix, retaining original row order."""
    codes, scales = _validated_groups(codes, scales)
    return (codes.astype("float32") * scales[..., None]).reshape(codes.shape[0], -1)


def repack_q4_0(codes, scales):
    """Exact Q4_0 repack; reject scale rounding rather than requantizing.

    Q4_0 represents 32 weights by an FP16 scale and 16 bytes, with the first
    half of the row in low nibbles and the second half in high nibbles.
    Signed codes -1,0,1 become unsigned 7,8,9. No scale fit is performed.
    """
    import numpy as np

    codes, scales = _validated_groups(codes, scales)
    with np.errstate(over="ignore", under="ignore"):
        half = scales.astype("<f2")
    if not np.array_equal(half.astype(np.float32), scales):
        raise ValueError("Scale cannot be represented exactly in Q4_0 FP16")
    rows, groups, width = codes.shape
    scale_bytes = np.repeat(half, width // 32, axis=1).reshape(rows, -1, 1).view(np.uint8)
    q = (codes.reshape(rows, -1, 32) + 8).astype(np.uint8)
    packed = q[..., :16] | (q[..., 16:] << 4)
    return np.concatenate((scale_bytes, packed), axis=-1).reshape(rows, -1)


def build_ternary_matmul(codes, scales):
    """Build an OpenVINO static matmul with exact integer/FP32 decompression.

    Uses int8 constants with per-group FP32 scales; the actual NPU compiler
    may transform precision, so execution and target parity must be measured.
    """
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    codes, scales = _validated_groups(codes, scales)
    rows, groups, width = codes.shape
    activation = ops.parameter([1, groups * width], np.float32, name="activation")
    expanded = ops.multiply(ops.convert(ops.constant(codes), "f32"),
                            ops.constant(scales[..., None]))
    weights = ops.reshape(expanded, ops.constant(np.array([rows, groups * width],
                                                          np.int64)), False)
    result = ops.matmul(activation, weights, False, True)
    result.output(0).get_tensor().set_names({"ternary_matmul"})
    return ov.Model([result], [activation], "qwen4_ternary_matmul")
