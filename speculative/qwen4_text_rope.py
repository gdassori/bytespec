"""Unscaled Qwen4 text-only rotary transform for the pre-cache Q/K boundary.

Text coordinates coincide across the three nonempty sections. The caller
must establish the unscaled mode and provide the checkpoint's frequency base.
The graph takes one small phase table, so advancing a position needs neither
a new graph nor trigonometric operations on the accelerator.
"""
import math
from struct import pack, unpack


def _f32(value):
    return unpack("<f", pack("<f", value))[0]


def text_phase(position, *, context, base, sections):
    """Return a [2, 32] cosine/sine table with a binary32 phase recurrence."""
    import numpy as np

    if (type(context) is not int or not 0 < context <= 1 << 24 or
            type(position) is not int or not 0 <= position < context):
        raise ValueError("Position outside the text context")
    if (not isinstance(sections, (tuple, list)) or tuple(sections) != (11, 11, 10, 0) or
            not all(type(n) is int for n in sections)):
        raise ValueError("Unsupported rotary sections")
    if type(base) not in (int, float) or not 1 < base <= float(np.finfo(np.float32).max):
        raise ValueError("Invalid rotary frequency base")
    step = _f32(_f32(base) ** (-1 / 32))
    if not 0 < step < 1:
        raise ValueError("Degenerate binary32 rotary frequency step")
    phase = np.empty((2, 32), dtype=np.float32)
    theta = float(position)
    for pair in range(32):
        phase[:, pair] = math.cos(theta), math.sin(theta)
        theta = _f32(theta * step)
    return phase


def text_rope_nodes(query, key, phase):
    """Rotate two head-major tensors. The unrotated tail is forwarded directly."""
    import numpy as np
    from openvino import opset13 as ops

    q, k = [list(x.get_output_shape(0)) for x in (query, key)]
    if (len(q) != 2 or len(k) != 2 or not 1 <= k[0] <= q[0] <= 1024 or q[0] % k[0]
            or q[1] != k[1] or not 64 <= q[1] <= 8192
            or list(phase.get_output_shape(0)) != [2, 32]):
        raise ValueError("Invalid Qwen4 Q/K or phase layout")

    axis = ops.constant(np.int64(0))
    cosine, sine = [ops.gather(phase, ops.constant(np.int64(i)), axis) for i in (0, 1)]
    lengths = [32, 32] + ([q[1] - 64] if q[1] > 64 else [])

    def rotate(node):
        split = ops.variadic_split(node, ops.constant(np.int64(1)),
                                   ops.constant(np.array(lengths, np.int64)))
        x, y = split.output(0), split.output(1)
        parts = [ops.subtract(ops.multiply(x, cosine), ops.multiply(y, sine)),
                 ops.add(ops.multiply(x, sine), ops.multiply(y, cosine))]
        if len(lengths) == 3:
            parts.append(split.output(2))
        return ops.concat(parts, 1)

    return rotate(query), rotate(key)
