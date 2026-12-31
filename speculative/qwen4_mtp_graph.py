"""Static one-token attention and expert graphs for Qwen4 next-token prediction."""
import math

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from speculative.qwen4_mtp_front import front_nodes
from speculative.qwen4_mtp_qkv import qkv_nodes
from speculative.qwen4_mtp_weights import CACHE_LIMIT
from speculative.qwen4_q8_0 import q8_0_weight_node
from speculative.qwen4_text_rope import text_rope_nodes


def _dims(*sizes):
    return ops.constant(np.array(sizes, np.int64))


def _reshape(node, *sizes):
    return ops.reshape(node, _dims(*sizes), False)


def _project(x, packed):
    return ops.matmul(x, q8_0_weight_node(packed), False, True)


def _silu(x):
    return ops.multiply(x, ops.sigmoid(x))


def _combine(residual, block, inject, lanes):
    gain = ops.multiply(ops.sigmoid(_reshape(inject, lanes, 1)), ops.constant(np.float32(2)))
    return ops.add(residual, ops.multiply(block, gain))


def _mix(residual, weights, eps, rank):
    lanes, width = weights.norm.shape
    mean = ops.reduce_mean(ops.multiply(residual, residual), _dims(-1), True)
    rms = ops.sqrt(ops.add(mean, ops.constant(np.float32(eps))))
    normalized = ops.multiply(ops.divide(residual, rms), ops.constant(np.asarray(weights.norm)))
    flat = _reshape(normalized, 1, lanes * width)
    scale = ops.constant(np.float32(1 / lanes))
    low = ops.multiply(_project(flat, weights.down[:rank]), scale)
    gates = ops.sigmoid(_project(_silu(low), weights.up))
    gated = _reshape(ops.multiply(flat, gates), lanes, width)
    mixed = ops.reduce_mean(gated, _dims(0), True)
    inject = None
    if len(weights.down) > rank:
        inject = ops.multiply(_project(flat, weights.down[rank:]), scale)
    return mixed, inject


def build_attention(weights):
    """Dense attention is exact here because the whole prefix fits the indexer budget."""
    lanes, width, rank = weights.front.geometry()
    heads, groups, dim = weights.qkv.geometry(width)
    inputs, (residual, mixed, inject) = front_nodes(weights.front)
    phase = ops.parameter([2, 32], np.float32, name="text_phase")
    keys = ops.parameter([groups, CACHE_LIMIT - 1, dim], np.float32, name="keys")
    values = ops.parameter([groups, CACHE_LIMIT - 1, dim], np.float32, name="values")
    mask = ops.parameter([1, 1, CACHE_LIMIT], np.float32, name="causal_mask")
    query, key, value, gate = qkv_nodes(weights.qkv, mixed)
    query, key = text_rope_nodes(query, key, phase)
    # The last slot is always current. Unused cache slots are masked on every call.
    full_k = ops.concat([keys, _reshape(key, groups, 1, dim)], 1)
    full_v = ops.concat([values, _reshape(value, groups, 1, dim)], 1)
    scores = ops.matmul(_reshape(query, groups, heads // groups, dim), full_k, False, True)
    scaled = ops.multiply(scores, ops.constant(np.float32(1 / math.sqrt(dim))))
    probs = ops.softmax(ops.add(scaled, mask), -1)
    context = _reshape(ops.matmul(probs, full_v, False, False), heads, dim)
    gated = ops.multiply(context, ops.sigmoid(gate))
    attention = _project(_reshape(gated, 1, heads*dim), weights.output)
    residual = _combine(residual, attention, inject, lanes)
    x, inject = _mix(residual, weights.ffn, weights.front.epsilon, rank)
    router = ops.matmul(x, ops.constant(np.asarray(weights.router)), False, True)
    shared_gate = ops.matmul(x, ops.constant(np.asarray(weights.shared_gate)), False, True)
    shared = weights.shared
    hidden = ops.multiply(_silu(_project(x, shared.gate)), _project(x, shared.up))
    shared_out = ops.multiply(_project(hidden, shared.down), ops.sigmoid(shared_gate))
    return ov.Model([key, value, residual, x, inject, router, shared_out],
                    [*inputs, phase, keys, values, mask], "qwen4_mtp_attention")


def build_experts(weights):
    """Pass just the selected Q8_0 codes and scales, with all matmuls on device."""
    lanes, width, rank = weights.front.geometry()
    count = weights.selected
    neurons = weights.routed.gate.shape[1]
    residual = ops.parameter([lanes, width], np.float32, name="residual")
    x = ops.parameter([1, width], np.float32, name="ffn_input")
    inject = ops.parameter([1, lanes], np.float32, name="ffn_inject")
    shared = ops.parameter([1, width], np.float32, name="shared")
    scores = ops.parameter([1, count], np.float32, name="selected_logits")
    inputs = [residual, x, inject, shared, scores]

    def project(activation, rows, columns, name):
        blocks = [count, rows, columns // 32]
        codes = ops.parameter([*blocks, 32], np.int8, name=name + "_codes")
        scales = ops.parameter([*blocks, 1], np.float16, name=name + "_scales")
        inputs.extend([codes, scales])
        matrix = ops.multiply(ops.convert(codes, "f32"), ops.convert(scales, "f32"))
        return ops.matmul(activation, _reshape(matrix, count, rows, columns), False, True)

    batch = ops.broadcast(x, _dims(count, 1, width))
    gate = project(batch, neurons, width, "gate")
    up = project(batch, neurons, width, "up")
    out = project(ops.multiply(_silu(gate), up), width, neurons, "down")
    # Renormalizing the selected softmax weights equals softmax of selected logits.
    probs = _reshape(ops.softmax(scores, -1), count, 1, 1)
    routed = ops.reduce_sum(ops.multiply(out, probs), _dims(0), False)
    if weights.expert_scale != 1.0:
        routed = ops.multiply(routed, ops.constant(np.float32(weights.expert_scale)))
    result = _combine(residual, ops.add(routed, shared), inject, lanes)
    head, _ = _mix(result, weights.head, weights.front.epsilon, rank)
    return ov.Model([result, head], inputs, "qwen4_mtp_experts")
