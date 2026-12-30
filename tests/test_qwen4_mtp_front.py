"""Independent numerical and supervisor controls. No accelerator needed."""
import base64
from hashlib import sha256
import json
import os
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

    def test_output_contract_includes_shape_and_precision(self):
        from benchmarks.native_runtime.mtp_npu_worker import checked_output

        ref = np.ones((16, 256), dtype=np.float32)
        self.assertIs(checked_output(ref, ref), ref)
        for bad in (ref.reshape(-1), ref.T, ref.astype(np.float16)):
            with self.assertRaises(ValueError):
                checked_output(bad, ref)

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
                for name, count in session.OUTPUTS.items():
                    sample["errors"][name] = dict(passed=True, relative_l2=0.,
                                                  max_abs_error=0., reference_peak=1.)
                    sample["hashes"][name] = {}
                    raw = struct.pack("<f", 1.)*count
                    for device in ("cpu", "npu"):
                        path = out / f"front-{token}-{name}-{device}.txt"
                        path.write_bytes(base64.b64encode(raw))
                        sample["hashes"][name][device] = sha256(raw).hexdigest()
            self.assertEqual(session.OUTPUTS, {"ingress": 8192, "hc_mixed": 2048,
                             "hc_inject": 4, "q_pre_rope": 4096, "k_pre_rope": 512,
                             "value": 512, "raw_gate": 4096})
            session.validate(out, result)
            gate = sample["errors"].pop("raw_gate")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                session.validate(out, result)
            sample["errors"]["raw_gate"] = gate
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

    def test_no_launch_without_confirmed_ac(self):
        for ac, temp in ((False, 55.), (None, 95.), (False, None)):
            with patch.object(session.hw, "conditions", return_value={"ac_online": ac, "cpu_max_c": temp}), \
                    patch.object(session.subprocess, "Popen") as popen:
                with self.assertRaises(session.hw.Deferred):
                    session.checked_setup({"conditions": [], "phase": "test"}, ["uv"], 1)
                popen.assert_not_called()

    def test_npu_preflight_and_hash_are_telemetry_only(self):
        def simulate_hash(report, output):
            report["phase"] = "hash-core"
            for _ in range(2):
                session.hw.check(report)

        env = dict(GITHUB_SHA="a"*40, GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1")
        samples = [dict(ac_online=True, cpu_max_c=t) for t in (80., 98., None)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env), \
                patch.object(session.hw, "conditions", side_effect=samples), \
                patch.object(session, "session", side_effect=simulate_hash), patch("builtins.print"):
            self.assertEqual(session.run(Path(tmp)), 0)
            report = json.loads((Path(tmp) / "mtp-npu-front.json").read_text())
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["thermal_policy"], "cpu_telemetry_only")
        self.assertIsNone(report["start_below_c"])
        self.assertIsNone(report["stop_at_c"])
        self.assertEqual([(r["phase"], r["cpu_max_c"]) for r in report["conditions"]],
                         [("preflight", 80.), ("hash-core", 98.), ("hash-core", None)])

    def test_setup_records_heat_and_missing_sensor_but_stops_on_power_loss(self):
        report = dict(conditions=[], phase="dependencies", **session.hw.telemetry_policy())
        readings = [dict(ac_online=True, cpu_max_c=98.), dict(ac_online=True, cpu_max_c=None),
                    dict(ac_online=False, cpu_max_c=65.)]
        with patch.object(session.hw, "conditions", side_effect=readings), \
                patch.object(session.subprocess, "Popen") as popen, patch.object(session.time, "sleep"), \
                patch.object(session.os, "killpg") as kill:
            child = popen.return_value.__enter__.return_value
            child.poll.return_value = None
            with self.assertRaisesRegex(session.hw.Deferred, "AC"):
                session.checked_setup(report, ["uv"], 10)
            popen.assert_called_once()
            kill.assert_called_once_with(child.pid, session.signal.SIGKILL)
            child.wait.assert_called_once()
        self.assertEqual([s["cpu_max_c"] for s in report["conditions"]], [98., None, 65.])
