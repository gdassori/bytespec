"""Independent numerical and supervisor controls. No accelerator needed."""
import base64
from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from benchmarks.native_runtime import mtp_npu_session as session
from benchmarks.native_runtime.mtp_npu_worker import compare
from speculative.qwen4_mtp_front import FrontWeights, dense_reference
from speculative.qwen4_mtp_hc import mix_reference
from speculative.qwen4_mtp_ingress import ingress_reference


def fixture():
    rng = np.random.default_rng(231)
    d, hc, rank = 32, 2, 32
    dense = []

    def packed(rows, width):
        codes = rng.integers(-128, 128, (rows, width), dtype=np.int8)
        scales = rng.choice([-0.00390625, 0.0078125], (rows, width//32)).astype("<f2")
        dense.append(codes.astype(np.float32) * scales.repeat(32, axis=1))
        raw = np.empty((rows, width//32, 34), np.uint8)
        raw[..., :2] = scales.view(np.uint8).reshape(rows, -1, 2)
        raw[..., 2:] = codes.view(np.uint8).reshape(rows, -1, 32)
        return raw.reshape(rows, -1)

    def f32(*shape):
        return rng.uniform(-1, 1, shape).astype(np.float32)

    w = FrontWeights(f32(d), f32(hc, d), packed(d, 2*d), f32(hc, d),
                     packed(rank+hc, hc*d), packed(hc*d, rank), 1e-6)
    token, hidden = f32(1, d), f32(hc, d)
    eh, down, up = dense
    ingress = ingress_reference(token[0], hidden, w.enorm, w.hnorm, eh, epsilon=w.epsilon)
    mixed, injection = mix_reference(ingress, w.attn_norm, down[:rank], up,
                                     epsilon=w.epsilon, inject=down[rank:])
    return w, token, hidden, (ingress, [mixed], [injection])


@unittest.skipIf(np is None, "NumPy is required for graph controls")
class FrontTests(unittest.TestCase):
    def test_dense_vs_scalar_and_bad_projection(self):
        from dataclasses import replace
        w, t, h, expected = fixture()
        for x, y in zip(dense_reference(w, t, h), expected):
            np.testing.assert_allclose(x, y, atol=1e-5, rtol=1e-5)
        for bad in (replace(w, up=w.up[:-1]), replace(w, epsilon=float("nan")),
                    replace(w, eh=w.eh[:, :-1]), replace(w, hnorm=w.hnorm[0])):
            with self.assertRaises(ValueError):
                bad.geometry()

    def test_error_limits(self):
        ref = np.ones((1, 100))
        self.assertTrue(compare(ref, ref + 0.01)["passed"])
        self.assertFalse(compare(ref, ref + 0.04)["passed"])
        changed = ref.copy()
        changed[0, 20] += 0.06
        self.assertFalse(compare(ref, changed)["passed"])
        with self.assertRaises(ValueError):
            compare(ref, ref * np.nan)


class SupervisorTests(unittest.TestCase):
    def test_exact_raw_evidence_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = {"execution_devices": ["NPU.0"], "samples": []}
            for token in session.TOKENS:
                sample = {"token": token, "infer_ns": [1]*session.REPEATS, "errors": {}, "hashes": {}}
                result["samples"].append(sample)
                for name, count in zip(session.NAMES, (8192, 2048, 4)):
                    sample["errors"][name] = dict(passed=True, relative_l2=0.,
                                                  max_abs_error=0., reference_peak=1.)
                    sample["hashes"][name] = {}
                    raw = struct.pack("<f", 1.)*count
                    for device in ("cpu", "npu"):
                        path = out / f"front-{token}-{name}-{device}.txt"
                        path.write_bytes(base64.b64encode(raw))
                        sample["hashes"][name][device] = sha256(raw).hexdigest()
            session.validate(out, result)
            for devices in (["CPU"], ["NPU", "CPU"], []):
                with self.assertRaises(ValueError):
                    session.validate(out, dict(result, execution_devices=devices))
            with self.assertRaises(ValueError):
                session.validate(out, dict(result, samples=result["samples"][:1]))
            path.write_bytes(base64.b64encode(bytes(len(raw))))
            with self.assertRaises(ValueError):
                session.validate(out, result)
            sample["hashes"][name][device] = sha256(bytes(len(raw))).hexdigest()
            with self.assertRaises(ValueError):
                session.validate(out, result)

    def test_no_launch_on_power_loss_or_heat(self):
        for ac, temp in ((False, 55.), (True, 95.), (True, None)):
            with patch.object(session.hw, "conditions", return_value={"ac_online": ac, "cpu_max_c": temp}), \
                    patch.object(session.subprocess, "Popen") as popen:
                with self.assertRaises(session.hw.Deferred):
                    session.checked_setup({"conditions": [], "phase": "test"}, ["uv"], 1)
                popen.assert_not_called()
