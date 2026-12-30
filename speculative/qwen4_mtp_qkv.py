"""One-token Qwen4 MTP projections before rotary embedding and KV updates.

The block-40 query projection alternates a query and its output gate per
head. Only Q and K receive RMS normalization. The raw gate is needed after
attention, so applying its sigmoid here would change the block boundary.
"""
from dataclasses import dataclass

from speculative.qwen4_q8_0 import decode_q8_0, q8_0_weight_node


@dataclass(frozen=True)
class QKVWeights:
    q: object
    k: object
    v: object
    q_norm: object
    k_norm: object
    epsilon: float

    def geometry(self, width):
        import numpy as np

        if type(width) is not int or width <= 0 or width % 32:
            raise ValueError("Invalid Q8_0 input width")
        for gamma in (self.q_norm, self.k_norm):
            if (gamma.ndim != 1 or not gamma.size or gamma.dtype != np.float32
                    or gamma.shape != self.q_norm.shape or not np.isfinite(gamma).all()):
                raise ValueError("Expected finite F32 per-channel RMS weights")
        eps = np.float32(self.epsilon)
        if eps.ndim or not np.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid RMS epsilon")
        for matrix in (self.q, self.k, self.v):
            if (matrix.ndim != 2 or matrix.dtype != np.uint8 or not len(matrix)
                    or matrix.shape[1] != width // 32 * 34):
                raise ValueError("Invalid packed attention projection")
        dim = len(self.q_norm)
        heads, q_tail = divmod(len(self.q), 2 * dim)
        kv_heads, k_tail = divmod(len(self.k), dim)
        if (not heads or not kv_heads or q_tail or k_tail or self.v.shape != self.k.shape
                or heads % kv_heads):
            raise ValueError("Invalid grouped attention heads")
        return heads, kv_heads, dim


def dense_qkv(weights, mixed):
    """CPU control, expanding only a single packed projection at a time."""
    import numpy as np

    if (mixed.ndim != 2 or mixed.shape[0] != 1 or mixed.dtype != np.float32
            or not np.isfinite(mixed).all()):
        raise ValueError("Expected one finite F32 mixed activation")
    _, _, dim = weights.geometry(mixed.shape[1])

    def project(matrix):
        codes, scales = decode_q8_0(matrix)
        dense = codes * scales.astype(np.float32)[..., None]
        return (dense.reshape(len(matrix), -1) @ mixed[0]).reshape(-1, dim)

    def rms(x, gamma):
        x = x.astype(np.float64)
        denom = np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + weights.epsilon)
        return (x * gamma / denom).astype(np.float32)

    pairs = project(weights.q)
    return (rms(pairs[::2], weights.q_norm), rms(project(weights.k), weights.k_norm),
            project(weights.v), pairs[1::2])


def qkv_nodes(weights, mixed):
    """Project the static HC mix directly, keeping compressed Q8_0 constants."""
    import numpy as np
    from openvino import opset13 as ops

    shape = list(mixed.get_output_shape(0))
    if len(shape) != 2 or shape[0] != 1:
        raise ValueError("Expected one static mixed activation")
    heads, kv_heads, dim = weights.geometry(int(shape[1]))

    def project(matrix, *dims):
        projected = ops.matmul(mixed, q8_0_weight_node(matrix), False, True)
        return ops.reshape(projected, ops.constant(np.array(dims, np.int64)), False)

    def rms(x, gamma):
        ms = ops.reduce_mean(ops.multiply(x, x), ops.constant(np.int64(-1)), True)
        denom = ops.sqrt(ops.add(ms, ops.constant(np.float32(weights.epsilon))))
        return ops.multiply(ops.divide(x, denom), ops.constant(gamma))

    pairs = project(weights.q, heads, 2, dim)
    axis = ops.constant(np.int64(1))
    q = ops.gather(pairs, ops.constant(np.int64(0)), axis)
    gate = ops.gather(pairs, ops.constant(np.int64(1)), axis)
    k = project(weights.k, kv_heads, dim)
    v = project(weights.v, kv_heads, dim)
    return rms(q, weights.q_norm), rms(k, weights.k_norm), v, gate


def build_front_qkv(front, weights):
    """Compose the projections with the ingress and HC graph without a host copy."""
    import numpy as np
    import openvino as ov
    from speculative.qwen4_mtp_front import front_nodes

    if np.float32(front.epsilon) != np.float32(weights.epsilon):
        raise ValueError("Inconsistent block RMS epsilon")
    parameters, outputs = front_nodes(front)
    projected = qkv_nodes(weights, outputs[1])
    for node, name in zip(projected, ("q_pre_rope", "k_pre_rope", "value", "raw_gate")):
        node.output(0).get_tensor().set_names({name})
    return ov.Model([*outputs, *projected], parameters, "qwen4_mtp_front_qkv")
