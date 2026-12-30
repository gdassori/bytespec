"""Qwen4 MTP ingress reference, before the trained attention/FFN block.

Tensor layout follows qwen4exp graph_mtp in TernaryNet/llama.cpp
7e927804233956317cd350fb9cc5d4f6e2ee5cb4. This is not a drafter:
the remaining MTP block, cache and vocabulary head are required.
"""
from __future__ import annotations

import math
from typing import Sequence


def _vector(values: Sequence[float], width: int) -> tuple[float, ...]:
    if len(values) != width:
        raise ValueError("Unexpected tensor width")
    result = tuple(float(x) for x in values)
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Non-finite tensor")
    return result


def _rms(values, weight, epsilon):
    scale = 1.0 / math.sqrt(math.fsum(x * x for x in values) / len(values) + epsilon)
    return tuple(x * scale * w for x, w in zip(values, weight))


def ingress_reference(token_embedding, hidden, enorm, hnorm, eh_proj, *, epsilon):
    """Evaluate one token: hidden [hc, d], weights [hc, d], projection [d, 2d].

    The caller supplies dequantized *trained* tensors and the pre-head
    residual (h_nextn), not the final mixed embedding. Each HC lane has
    its own hidden norm; the normalized token is broadcast to all lanes.
    Projection rows are conventional output-major, unlike GGML dimensions.
    """
    d = len(enorm)
    hc = len(hnorm)
    if d == 0 or hc == 0 or len(hidden) != hc or len(eh_proj) != d:
        raise ValueError("Unexpected MTP ingress dimensions")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid RMS epsilon")
    token = _rms(_vector(token_embedding, d), _vector(enorm, d), epsilon)
    projection = tuple(_vector(row, 2 * d) for row in eh_proj)
    output = []
    for lane, weight in zip(hidden, hnorm):
        normalized = _rms(_vector(lane, d), _vector(weight, d), epsilon)
        joined = token + normalized
        output.append(tuple(math.fsum(a * b for a, b in zip(row, joined))
                            for row in projection))
    if not all(math.isfinite(x) for row in output for x in row):
        raise ValueError("Non-finite MTP output")
    return tuple(output)


def build_ingress_model(enorm, hnorm, eh_proj, *, epsilon):
    """Build the single-token static OpenVINO ingress graph, without compiling.

    Parameters are dequantized checkpoint weights, not randomly initialized.
    This graph deliberately does not expose a proposal or performance API.
    """
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    e = np.asarray(enorm, dtype=np.float32)
    h = np.asarray(hnorm, dtype=np.float32)
    p = np.asarray(eh_proj, dtype=np.float32)
    if e.ndim != 1 or h.ndim != 2 or p.ndim != 2:
        raise ValueError("Unexpected MTP ingress ranks")
    d = e.shape[0]
    hc = h.shape[0]
    if not d or not hc or h.shape != (hc, d) or p.shape != (d, 2 * d):
        raise ValueError("Unexpected MTP ingress dimensions")
    if not all(np.isfinite(w).all() for w in (e, h, p)):
        raise ValueError("Non-finite MTP weights")
    eps = np.float32(epsilon)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid RMS epsilon")

    tok = ops.parameter([1, d], np.float32, name="token_embedding")
    hidden = ops.parameter([hc, d], np.float32, name="h_nextn")

    def rms(x, w):
        square = ops.multiply(x, x)
        mean = ops.reduce_mean(square, ops.constant(np.array([-1], np.int64)), True)
        return ops.multiply(ops.divide(x, ops.sqrt(ops.add(mean, ops.constant(eps)))),
                            ops.constant(w))

    token = ops.broadcast(rms(tok, e), ops.constant(np.array([hc, d], np.int64)))
    residual = rms(hidden, h)
    joined = ops.concat([token, residual], -1)
    output = ops.matmul(joined, ops.constant(p), False, True)
    output.output(0).get_tensor().set_names({"mtp_eh_proj"})
    return ov.Model([output], [tok, hidden], "qwen4_mtp_ingress")
