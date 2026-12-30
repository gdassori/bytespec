"""Independent scalar QKV oracle for the trained MTP attention layout."""
from dataclasses import replace
import math
import struct
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from speculative.qwen4_mtp_qkv import QKVWeights, dense_qkv


def fixture(mixed=None):
    rng = np.random.default_rng(23140)
    width, heads, kv_heads, dim = 32, 4, 2, 8
    if mixed is None:
        mixed = rng.uniform(-1, 1, (1, width))
    mixed = np.asarray(mixed, dtype=np.float32)
    activation = mixed[0].tolist()

    def projection(rows):
        raw, expected = [], []
        for index in range(rows):
            scale = (-0.00390625, 0.015625, 0.0078125)[index % 3]
            codes = rng.integers(-128, 128, width).tolist()
            raw.append(struct.pack("<e32b", scale, *codes))
            expected.append(math.fsum(x * c * scale for x, c in zip(activation, codes)))
        packed = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(rows, 34).copy()
        return packed, np.array(expected, dtype=np.float64).reshape(-1, dim)

    q, interleaved = projection(2 * heads * dim)
    k, key = projection(kv_heads * dim)
    v, value = projection(kv_heads * dim)
    q_norm = rng.uniform(-1, 2, dim).astype(np.float32)
    k_norm = rng.uniform(-1, 2, dim).astype(np.float32)
    weights = QKVWeights(q, k, v, q_norm, k_norm, 1e-6)

    def normalize(rows, gamma):
        result = []
        for row in rows:
            rms = math.sqrt(math.fsum(x * x for x in row) / dim + weights.epsilon)
            result.append([float(x) * float(g) / rms for x, g in zip(row, gamma)])
        return np.asarray(result, dtype=np.float64)

    return weights, mixed, (normalize(interleaved[::2], q_norm), normalize(key, k_norm),
                            value, interleaved[1::2])


@unittest.skipIf(np is None, "NumPy is required for graph controls")
class QKVTests(unittest.TestCase):
    def test_per_head_norm_and_raw_interleaved_gate(self):
        for mixed in (None, np.zeros((1, 32), dtype=np.float32)):
            w, x, expected = fixture(mixed)
            self.assertEqual(w.geometry(32), (4, 2, 8))
            actual = dense_qkv(w, x)
            self.assertEqual(len(actual), 4)
            for output, reference in zip(actual, expected):
                self.assertEqual(output.shape, reference.shape)
                np.testing.assert_allclose(output, reference, atol=1e-5, rtol=1e-5)

    def test_invalid_geometry(self):
        w, _, _ = fixture()
        for width in (0, 31, 64):
            with self.subTest(width=width), self.assertRaises(ValueError):
                w.geometry(width)
        for kwargs in (dict(q=w.q[:-1]), dict(q=w.q[:48]), dict(q=w.q[:0]),
                       dict(k=w.k[:-1], v=w.v[:-1]), dict(v=w.v[:8]),
                       dict(q_norm=w.q_norm[None]), dict(k_norm=w.k_norm[:-1]),
                       dict(q=w.q.astype(np.int8)), dict(k=w.k[:, :-1]),
                       dict(epsilon=0), dict(epsilon=float("nan")), dict(epsilon=1e-60),
                       dict(k_norm=np.full(8, np.inf, np.float32))):
            with self.subTest(fields=tuple(kwargs)), self.assertRaises(ValueError):
                replace(w, **kwargs).geometry(32)

    def test_nonfinite_scale_or_invalid_activation(self):
        w, x, _ = fixture()
        for bad in (x[0], np.repeat(x, 2, axis=0), x * np.nan):
            with self.assertRaises(ValueError):
                dense_qkv(w, bad)
        invalid = w.v.copy()
        invalid[0, :2] = [0, 0x7c]  # Positive binary16 infinity.
        with self.assertRaises(ValueError):
            dense_qkv(replace(w, v=invalid), x)

    def test_block_40_tensor_binding(self):
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        from benchmarks.native_runtime import mtp_npu_worker as worker

        tensors = []
        stream = io.BytesIO()
        for name, rows, marker in (("q", 8192, 3), ("k", 512, 5), ("v", 512, 7),
                                   ("q_norm", 256, 11), ("k_norm", 256, 13)):
            norm = name.endswith("_norm")
            shape = (rows,) if norm else (2048, rows)
            size = rows * (4 if norm else 64 * 34)
            tensors.append(SimpleNamespace(name="blk.40.attn_" + name + ".weight",
                                           shape=shape, kind=0 if norm else 8,
                                           n_bytes=size, offset=stream.tell()))
            stream.write(struct.pack("<f", marker) if norm else bytes([0, 0, marker]))
            stream.seek(tensors[-1].offset + size - 1)
            stream.write(b"\0")
        header = SimpleNamespace(tensors=tensors, data_base=0,
                                 metadata={"qwen4exp.attention.layer_norm_rms_epsilon": 1e-6})
        inventory = {"mtp_layer": 40, "selected_rotated_tensors": []}
        with patch.object(worker, "read_directory", return_value=header), \
                patch.object(worker, "describe_mtp", return_value=inventory):
            w = worker.load_qkv_weights(stream)
            self.assertEqual(w.geometry(2048), (16, 2, 256))
            self.assertEqual([w.q[0, 2], w.k[0, 2], w.v[0, 2], w.q_norm[0], w.k_norm[0]],
                             [3, 5, 7, 11, 13])
            tensors[0].kind = 0
            with self.assertRaisesRegex(ValueError, "geometry"):
                worker.load_qkv_weights(stream)
            inventory["selected_rotated_tensors"] = [tensors[0].name]
            with self.assertRaisesRegex(ValueError, "rotated"):
                worker.load_qkv_weights(stream)
