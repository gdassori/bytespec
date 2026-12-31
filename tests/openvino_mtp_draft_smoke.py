"""OpenVINO CPU controls for the full MTP path using small synthetic weights."""
import unittest
from unittest.mock import Mock

import numpy as np

from speculative.qwen4_mtp_draft import MtpDraft, _Endpoint
from speculative.qwen4_mtp_front import FrontWeights, dense_reference
from speculative.qwen4_mtp_qkv import QKVWeights, dense_qkv
from speculative.qwen4_mtp_weights import DraftWeights, Experts, Mix
from speculative.qwen4_text_rope import text_phase


def _fixture():
    rng = np.random.default_rng(225)
    width, lanes, rank, dim = 128, 4, 32, 96
    neurons, experts, vocab = 32, 5, 13

    def norm(*shape):
        return rng.uniform(0.65, 1.35, shape).astype(np.float32)

    def packed(rows, columns, count=None):
        count_shape = (count,) if count else ()
        raw = rng.integers(0, 256, (*count_shape, rows, columns//32, 34), np.uint8)
        scales = rng.choice([-1., 1.], raw.shape[:-1]) / (72 * np.sqrt(columns))
        raw[..., :2] = scales.astype("<f2").view(np.uint8).reshape(*raw.shape[:-1], 2)
        return raw.reshape(*count_shape, rows, -1)

    def ternary(rows, size):
        raw = rng.integers(0, 256, (rows, size), np.uint8)
        raw[:, :2] = np.array([0.02], "<f2").view(np.uint8)
        return raw

    def expert(count=None):
        return Experts(packed(neurons, width, count), packed(neurons, width, count),
                       packed(width, neurons, count))

    def mix(extra):
        return Mix(norm(lanes, width), packed(rank+extra, lanes*width),
                   packed(lanes*width, rank))

    attn = mix(lanes)
    front = FrontWeights(norm(width), norm(lanes, width), packed(width, 2*width),
                         attn.norm, attn.down, attn.up, 1e-6)
    qkv = QKVWeights(packed(8*dim, width), packed(2*dim, width), packed(2*dim, width),
                     norm(dim), norm(dim), 1e-6)
    router = rng.standard_normal((experts+1, width)).astype(np.float32)
    return DraftWeights(front, qkv, packed(width, 4*dim), mix(lanes), router[:-1], router[-1:],
                        expert(), expert(experts), 2, mix(0), ternary(vocab, 80), ternary(6, 108),
                        ternary(vocab-6, 80), rng.permutation(vocab), 1e7, (11, 11, 10, 0), 1.25)


def _reference(w, token, hidden, cache, *, high_tier_only=False):
    """Dense NumPy control using only live cache entries and separate expert matvecs."""
    def dense(tensor):
        blocks = np.frombuffer(tensor.tobytes(), dtype=[("s", "<f2"), ("q", "i1", (32,))])
        return (blocks["s"].astype(np.float64)[:, None] * blocks["q"]).reshape(len(tensor), -1)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def softmax(x):
        exp = np.exp(x - x.max())
        return exp / exp.sum()

    def mix(x, weights):
        norm = x * weights.norm / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + w.front.epsilon)
        down = dense(weights.down) @ norm.ravel() / len(x)
        low = down[:32]
        gate = sigmoid(dense(weights.up) @ (low * sigmoid(low)))
        return (norm * gate.reshape(x.shape)).mean(axis=0), down[32:]

    def expert(x, weights, index=None):
        gate, up, down = [dense(m if index is None else m[index])
                          for m in (weights.gate, weights.up, weights.down)]
        y = gate @ x
        return down @ (y * sigmoid(y) * (up @ x))

    residual, x, inject = dense_reference(w.front, w.token_row(token), hidden)
    q, k, v, gate = dense_qkv(w.qkv, x)
    c, s = text_phase(len(cache), context=128, base=w.base, sections=w.sections)
    for m in (q, k):
        complex_pairs = (m[:, :32] + 1j*m[:, 32:64]) * (c + 1j*s)
        m[:, :32], m[:, 32:64] = complex_pairs.real, complex_pairs.imag
    cache.append((k, v))
    ctx = []
    for i, query in enumerate(q):
        group = i // 2
        scores = np.array([key[group] @ query for key, _ in cache]) / np.sqrt(len(query))
        ctx.append(softmax(scores) @ np.stack([value[group] for _, value in cache]))
    attention = dense(w.output) @ (np.stack(ctx) * sigmoid(gate)).ravel()
    residual = residual + 2 * sigmoid(inject.T) * attention
    x, inject = mix(residual, w.ffn)
    probs = softmax(w.router @ x)
    chosen = np.argsort(-probs)[:w.selected]
    routed = sum(expert(x, w.routed, i)*probs[i] for i in chosen) / probs[chosen].sum()
    shared = expert(x, w.shared) * sigmoid(w.shared_gate @ x)
    residual += 2 * sigmoid(inject[:, None]) * (routed * w.expert_scale + shared)
    head, _ = mix(residual, w.head)
    logits = np.concatenate([dense(shard) @ head for shard in w.vocabulary(chunk_rows=3)])
    if high_tier_only:
        logits[len(w.hi):] = -np.inf
    return int(np.argmax(logits[w.inverse])), residual


class Qwen4MtpDraftSmoke(unittest.TestCase):
    def test_permuted_high_tier_draft(self):
        w = _fixture()
        draft = MtpDraft.__new__(MtpDraft)
        draft._initialize(w, "CPU", high_tier_only=True)
        self.assertEqual(draft.details()["vocabulary"], "high-tier-only")
        self.assertEqual(draft.details()["vocab_rows"], len(w.hi))
        plane_bytes = sum(t.nbytes for t in (w.routed.gate, w.routed.up, w.routed.down))
        self.assertEqual(draft.details()["expert_plane_bytes"], plane_bytes)
        hidden = np.random.default_rng(27).standard_normal(w.front.hnorm.shape).astype(np.float32)
        cache = []
        for position, token in enumerate((7, 9, 5)):
            expected, state = _reference(w, token, hidden, cache, high_tier_only=True)
            actual, hidden = draft.step(token, hidden, position)
            self.assertEqual(actual, expected)
            self.assertLess(w.inverse[actual], len(w.hi))
            np.testing.assert_allclose(hidden, state, atol=2e-5, rtol=2e-5)

    def test_cpu_graph_and_rollback(self):
        w = _fixture()
        draft = MtpDraft.__new__(MtpDraft)
        draft._initialize(w, "CPU")
        hidden = np.random.default_rng(17).standard_normal(w.front.hnorm.shape).astype(np.float32)
        cache = []
        for position, token in enumerate((5, 0, 3)):
            expected, state = _reference(w, token, hidden, cache)
            actual, residual = draft.step(token, hidden, position)
            self.assertEqual(actual, expected)
            np.testing.assert_allclose(residual, state, atol=2e-5, rtol=2e-5)
            if position == 0:
                first = residual.copy()
            if position == 1:
                second = residual.copy()
            hidden = residual
        draft.rollback(1)
        draft.prime(0, first, 1)
        replay, state = draft.step(3, second, 2)
        self.assertEqual(actual, replay)
        np.testing.assert_allclose(residual, state, atol=2e-5, rtol=2e-5)
        self.assertEqual(draft.details()["execution_devices"], ["CPU"])
        self.assertEqual(len(draft.details()["samples"]), 5)
        for args in ((0, second, 2), (0, second, 4), (-1, second, 3), (5, second[0], 3)):
            with self.assertRaises(ValueError):
                draft.step(*args)
        self.assertEqual(draft.length, 3)
        with self.assertRaises(ValueError):
            draft.rollback(4)
        keys = draft.keys.copy()
        draft.head[-1] = Mock(side_effect=RuntimeError("device unavailable"))
        with self.assertRaises(RuntimeError):
            draft.step(1, second, 3)
        self.assertEqual(draft.length, 3)
        np.testing.assert_array_equal(draft.keys, keys)

    def test_disallow_device_fallback(self):
        core = Mock()
        for devices in (["CPU"], ["NPU", "CPU"], []):
            core.compile_model.return_value.get_property.return_value = devices
            with self.assertRaises(RuntimeError):
                _Endpoint(core, Mock(), "NPU")


if __name__ == "__main__":
    unittest.main()
