"""First-party Q8_0 weight projection for the independent Qwen4 graph.

Each GGUF row contains 34-byte blocks: one little-endian binary16 scale
and 32 signed int8 coefficients. No activation requantization, external
runtime, device compilation, or host F32 weight expansion is performed.
The compiler may transform these constants; NPU execution and memory
traffic remain unverified until measured on the actual device.
"""
from __future__ import annotations


def decode_q8_0(raw):
    """Return contiguous int8 codes [rows, blocks, 32] and F16 scales.

    Accept nonempty uint8 arrays [rows, packed_bytes_per_row]. Each row
    must independently contain complete blocks. Returned arrays own their
    data, including when the input is a read-only or strided mapping.
    """
    import numpy as np

    raw = np.asarray(raw)
    if raw.dtype != np.uint8 or raw.ndim != 2 or not all(raw.shape):
        raise ValueError("Expected nonempty packed uint8 Q8_0 rows")
    if raw.shape[1] % 34:
        raise ValueError("Partial Q8_0 block in row")
    blocks = np.ascontiguousarray(raw).reshape(raw.shape[0], -1, 34)
    scales = np.ascontiguousarray(blocks[..., :2]).view("<f2")
    scales = scales.reshape(blocks.shape[:2]).astype(np.float16, copy=True)
    if not np.isfinite(scales).all():
        raise ValueError("Non-finite Q8_0 scale")
    codes = blocks[..., 2:].view(np.int8).copy(order="C")
    return codes, scales


def q8_0_weight_node(raw):
    """Build a static output-major weight node, reusable in larger graphs."""
    import numpy as np
    from openvino import opset13 as ops

    codes, scales = decode_q8_0(raw)
    rows, groups, _ = codes.shape
    expanded = ops.multiply(ops.convert(ops.constant(codes), "f32"),
                            ops.convert(ops.constant(scales[..., None]), "f32"))
    return ops.reshape(expanded,
                       ops.constant(np.array([rows, groups * 32], np.int64)),
                       False)


def build_q8_0_matmul(raw):
    """Build one single-token F32 projection without compiling any device."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    weights = q8_0_weight_node(raw)
    _, width = weights.get_output_shape(0)
    activation = ops.parameter([1, width], np.float32, name="activation")
    result = ops.matmul(activation, weights, False, True)
    result.output(0).get_tensor().set_names({"q8_0_matmul"})
    return ov.Model([result], [activation], "qwen4_q8_0_matmul")
