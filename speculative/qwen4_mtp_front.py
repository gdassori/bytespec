"""Static one-token Qwen4 MTP ingress and first HC attention mix.

The supplied hidden tensor is the four-lane pre-head residual in production.
The numerical probe uses adjacent checkpoint embeddings as test inputs.
"""
from dataclasses import dataclass

from speculative.qwen4_q8_0 import q8_0_weight_node


@dataclass(frozen=True)
class FrontWeights:
    enorm: object
    hnorm: object
    eh: object
    attn_norm: object
    down_inject: object
    up: object
    epsilon: float

    def geometry(self):
        import numpy as np
        if self.hnorm.ndim != 2:
            raise ValueError("Expected lane-major hidden normalization")
        hc, d = self.hnorm.shape
        if hc < 2 or not d or d % 32 or self.down_inject.ndim != 2:
            raise ValueError("Invalid HC layout")
        rank = self.down_inject.shape[0] - hc
        if rank <= 0 or rank % 32:
            raise ValueError("Invalid HC rank")
        for value, shape in ((self.enorm, (d,)), (self.hnorm, (hc, d)),
                             (self.attn_norm, (hc, d))):
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid normalization weights")
        eps = np.float32(self.epsilon)
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid RMS epsilon")
        for packed, rows, cols in ((self.eh, d, 2*d), (self.down_inject, rank+hc, hc*d),
                                   (self.up, hc*d, rank)):
            if packed.dtype != np.uint8 or packed.shape != (rows, cols//32*34):
                raise ValueError("Invalid packed Q8_0 shape")
        return hc, d, rank


def front_nodes(weights):
    """Compose Q8_0 projections, lane RMS, SiLU gating and raw injection."""
    import numpy as np
    from openvino import opset13 as ops

    hc, d, rank = weights.geometry()
    token = ops.parameter([1, d], np.float32, name="token_embedding")
    hidden = ops.parameter([hc, d], np.float32, name="h_nextn")
    inv = ops.constant(np.float32(1 / hc))

    def dims(*values):
        return ops.constant(np.array(values, np.int64))

    def rms(x, gamma):
        mean = ops.reduce_mean(ops.multiply(x, x), dims(-1), True)
        denom = ops.sqrt(ops.add(mean, ops.constant(np.float32(weights.epsilon))))
        return ops.multiply(ops.divide(x, denom), ops.constant(gamma))

    def project(x, matrix):
        return ops.matmul(x, q8_0_weight_node(matrix), False, True)

    e = ops.broadcast(rms(token, weights.enorm), dims(hc, d))
    inputs = ops.concat([e, rms(hidden, weights.hnorm)], -1)
    ingress = project(inputs, weights.eh)
    flat = ops.reshape(rms(ingress, weights.attn_norm), dims(1, hc*d), False)
    low = ops.multiply(project(flat, weights.down_inject[:rank]), inv)
    injection = ops.multiply(project(flat, weights.down_inject[rank:]), inv)
    gates = ops.sigmoid(project(ops.multiply(low, ops.sigmoid(low)), weights.up))
    lanes = ops.reshape(ops.multiply(flat, gates), dims(hc, d), False)
    mixed = ops.reduce_mean(lanes, dims(0), True)
    outputs = [ingress, mixed, injection]
    for node, name in zip(outputs, ("ingress", "hc_mixed", "hc_inject")):
        node.output(0).get_tensor().set_names({name})
    return [token, hidden], outputs


def build_front(weights):
    import openvino as ov
    parameters, outputs = front_nodes(weights)
    return ov.Model(outputs, parameters, "qwen4_mtp_front")


def dense_reference(weights, token, hidden):
    """Independent CPU control. Expand only these three small projections."""
    import numpy as np
    hc, d, rank = weights.geometry()
    if token.shape != (1, d) or hidden.shape != (hc, d):
        raise ValueError("Invalid MTP inputs")

    def dense(raw):
        blocks = np.frombuffer(raw.tobytes(), dtype=[("s", "<f2"), ("q", "i1", (32,))])
        matrix = blocks["q"] * blocks["s"].astype(np.float32)[:, None]
        if not np.isfinite(matrix).all():
            raise ValueError("Invalid Q8_0 scale")
        return matrix.reshape(len(raw), -1)

    def rms(x, gamma):
        x = x.astype(np.float64)
        return (x * gamma / np.sqrt(np.mean(x*x, axis=1, keepdims=True)
                                     + weights.epsilon)).astype(np.float32)

    def sigmoid(x):
        return np.exp(-np.logaddexp(0, -x))

    e = np.broadcast_to(rms(token, weights.enorm), (hc, d))
    inputs = np.concatenate([e, rms(hidden, weights.hnorm)], axis=-1)
    ingress = inputs @ dense(weights.eh).T
    flat = rms(ingress, weights.attn_norm).reshape(1, -1)
    merged = (flat @ dense(weights.down_inject).T) / hc
    low = merged[:, :rank]
    gates = sigmoid((low * sigmoid(low)) @ dense(weights.up).T)
    mixed = (flat*gates).reshape(hc, d).mean(axis=0, keepdims=True)
    return ingress, mixed, merged[:, rank:]
