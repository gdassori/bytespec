"""Single-token Qwen4 MTP hyper-connection mixing and residual scatter.

Matches the unfused build_hc_mix/build_hc_combine of qwen4exp at
TernaryNet/llama.cpp 7e927804233956317cd350fb9cc5d4f6e2ee5cb4.
Weights are dequantized, output-major GGUF tensors with folded norm gamma.
This is a subgraph, not the attention, MoE, vocabulary head or drafter.
"""
from __future__ import annotations

import math

from speculative.qwen4_mtp_ingress import _rms, _vector


def _matrix(values, rows, cols):
    if len(values) != rows:
        raise ValueError("Unexpected tensor height")
    return tuple(_vector(row, cols) for row in values)


def _weights(norm, down, up, inject, epsilon):
    hc = len(norm)
    d = len(norm[0]) if hc else 0
    rank = len(down)
    if not hc or not d or not rank or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid HC geometry or epsilon")
    n = hc * d
    return (hc, d, _matrix(norm, hc, d), _matrix(down, rank, n),
            _matrix(up, n, rank),
            None if inject is None else _matrix(inject, hc, n))


def split_down_inject(weight, *, rank, hc):
    """Split the converter's merged down + injection tensor by output rows."""
    if type(rank) is not int or type(hc) is not int or min(rank, hc) < 1:
        raise ValueError("Invalid HC split geometry")
    if len(weight) != rank + hc or not len(weight[0]):
        raise ValueError("Unexpected merged projection shape")
    rows = _matrix(weight, rank + hc, len(weight[0]))
    return rows[:rank], rows[rank:]


def _mv(weight, vector):
    return tuple(math.fsum(a * b for a, b in zip(row, vector)) for row in weight)


def _sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def mix_reference(residual, norm, down, up, *, epsilon, inject=None):
    """Return mixed [d] and optional raw injection [hc], not sigmoid scatter."""
    hc, d, norm, down, up, inject = _weights(norm, down, up, inject, epsilon)
    residual = _matrix(residual, hc, d)
    flat = tuple(x for lane, gamma in zip(residual, norm)
                 for x in _rms(lane, gamma, epsilon))
    low = tuple(x / hc for x in _mv(down, flat))
    gate = _mv(up, tuple(x * _sigmoid(x) for x in low))
    gated = tuple(x * _sigmoid(g) for x, g in zip(flat, gate))
    mixed = tuple(math.fsum(gated[lane * d + j] for lane in range(hc)) / hc
                  for j in range(d))
    raw = None if inject is None else tuple(x / hc for x in _mv(inject, flat))
    return mixed, raw


def combine_reference(residual, block, injection):
    """Scatter block output using 2*sigmoid(raw injection), preserving lanes."""
    hc, d = len(residual), len(block)
    if not hc or not d:
        raise ValueError("Invalid HC geometry")
    block = _vector(block, d)
    residual = _matrix(residual, hc, d)
    injection = _vector(injection, hc)
    return tuple(tuple(x + 2 * _sigmoid(w) * b for x, b in zip(lane, block))
                 for lane, w in zip(residual, injection))


def build_mix_model(norm, down, up, *, epsilon, inject=None):
    """Build static single-token OpenVINO mix, with optional injection output."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    hc, d, norm, down, up, inject = _weights(norm, down, up, inject, epsilon)
    def const(w):
        tensor = np.asarray(w, dtype=np.float32)
        if not np.isfinite(tensor).all():
            raise ValueError("Non-finite F32 HC tensor")
        return ops.constant(tensor)

    def reshape(x, shape):
        return ops.reshape(x, ops.constant(np.asarray(shape, np.int64)), False)

    def project(x, w):
        return ops.matmul(x, const(w), False, True)

    residual = ops.parameter([hc, d], np.float32, name="residual")
    eps = np.float32(epsilon)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid F32 epsilon")
    mean = ops.reduce_mean(ops.multiply(residual, residual),
                           ops.constant(np.array([-1], np.int64)), True)
    normalized = ops.multiply(ops.divide(residual, ops.sqrt(ops.add(mean, const(eps)))),
                              const(norm))
    flat = reshape(normalized, [1, hc * d])
    low = ops.multiply(project(flat, down), const(1 / hc))
    activated = ops.multiply(low, ops.sigmoid(low))
    gate = project(activated, up)
    gated = reshape(ops.multiply(flat, ops.sigmoid(gate)), [hc, d])
    mixed = ops.reduce_mean(gated, ops.constant(np.array([0], np.int64)), False)
    mixed.output(0).get_tensor().set_names({"hc_mixed"})
    outputs = [mixed]
    if inject is not None:
        raw = reshape(ops.multiply(project(flat, inject), const(1 / hc)), [hc])
        raw.output(0).get_tensor().set_names({"hc_inject"})
        outputs.append(raw)
    return ov.Model(outputs, [residual], "qwen4_mtp_hc_mix")


def build_combine_model(*, hc, d):
    """Build static residual scatter; raw injection is an explicit input."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    if type(hc) is not int or type(d) is not int or min(hc, d) < 1:
        raise ValueError("Invalid HC geometry")
    residual = ops.parameter([hc, d], np.float32, name="residual")
    block = ops.parameter([d], np.float32, name="block")
    injection = ops.parameter([hc], np.float32, name="injection")
    scatter = ops.multiply(ops.sigmoid(injection), ops.constant(np.float32(2)))
    scatter = ops.reshape(scatter, ops.constant(np.array([hc, 1], np.int64)), False)
    output = ops.add(residual, ops.multiply(block, scatter))
    output.output(0).get_tensor().set_names({"hc_combine"})
    return ov.Model([output], [residual, block, injection], "qwen4_mtp_hc_combine")
