"""Offline receipt tests for three iGPU-only greedy trials and the T3 probe."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_session_decode as session, intel_session, intel_worker


class IntelDecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "decode.json"
        self.result = dict(schema_version=5, seed=248044, target_backend="level_zero", kv="fp32",
                           method="greedy", vendor_id=0x8086, device_id=0x7d51, blocks=40,
                           vocabulary=248320, weight_bytes=11_807_281_152, pack_ns=1000, trials=[])
        for seconds in (3, 4, 5):
            self.result["trials"].append(dict(tokens=list(range(64)), elapsed_ns=seconds*10**9,
                                              tok_s=64/seconds, warm_ns=100, first_token=47,
                                              step_ns=[2000]*64, queue_ns=[1000]*64, submissions=64,
                                              dispatches=1825*64))
        self.fingerprint = sha256(struct.pack("<65I", 47, *range(64))).hexdigest()

    def validate(self, cpu_matches=True):
        self.path.write_text(json.dumps(self.result))
        for i, trial in enumerate(self.result["trials"]):
            self.path.with_name(f"target-{i}.json").write_text(json.dumps(trial))
        report = {}
        with patch.object(session, "CPU_CONTROL_SHA256", self.fingerprint if cpu_matches else "0"*64):
            session.validate(self.path, 14*10**9, report)
        return report

    def test_full_graph_and_cpu_identity(self):
        self.assertEqual(self.validate()["performance"]["median_tok_s"], 16.)
        with self.assertRaisesRegex(ValueError, "CPU control"):
            self.validate(False)
        self.result["trials"][2]["tokens"][0] = 18
        with self.assertRaisesRegex(ValueError, "CPU control"):
            self.validate()
        self.result["pack_ns"] = 3*10**9
        with self.assertRaisesRegex(ValueError, "Sequential"):
            self.validate()

    def test_reject_partial_or_impossible_gpu_evidence(self):
        for key, value in (("blocks", 39), ("vocabulary", 40960), ("device_id", 0x7d55),
                           ("weight_bytes", 123), ("npu", {}), ("trials", self.result["trials"][:2])):
            with self.subTest(key=key), patch.dict(self.result, {key: value}), self.assertRaises(ValueError):
                self.validate()
        trial = self.result["trials"][1]
        for key, value in (("submissions", 63), ("dispatches", 40), ("queue_ns", [2001]*64),
                           ("tok_s", 64), ("tokens", [False]*64)):
            with self.subTest(key=key), patch.dict(trial, {key: value}), self.assertRaises(ValueError):
                self.validate()

    def test_worker_uses_only_standard_library(self):
        import subprocess
        import sys

        subprocess.run([sys.executable, "-EsS", "-c",
                        "import sys; from benchmarks.native_runtime import intel_session_decode, intel_worker; "
                        "assert not any('npu' in m or 'openvino' in m or 'numpy' in m for m in sys.modules)"],
                       check=True)

    def test_greedy_reset_and_rounds(self):
        from array import array
        from types import SimpleNamespace

        class Stub:
            resets = 0

            def bs_reset(self, engine, address, length):
                self.resets += 1

            def bs_step(self, engine, batch, draft, raw, ids, hidden):
                if batch != 1 or draft != 0xffffffff or hidden is not None:
                    raise ValueError("Expected single position")
                ids[0] = raw[0] + 1
                return 1

        lib = Stub()
        graph = SimpleNamespace(arena=array("f", [0, 0]))
        gather = SimpleNamespace(rows=lambda history: bytes([len(history)]) + bytes(intel_worker.FRAME-1))
        target = intel_worker.Target(lib, None, graph, gather, ())
        target.counts[1] = 1825
        for _ in range(intel_worker.TRIALS):
            trial = target.measure()
            self.assertEqual(trial["tokens"], list(range(3, 67)))
            self.assertEqual(trial["submissions"], 64)
            self.assertEqual(trial["first_token"], 2)
        self.assertEqual(lib.resets, 3)

    def test_projection(self):
        self.assertEqual(intel_worker.reference(bytes(432), [1]*2048), 0)
        raw = dict(vendor=0x8086, device=0x7d51, frequency_hz=10**9, timestamp_bits=32,
                   samples=[dict(arm=a, ticks=1200, wall_ns=1300) for a in intel_session.ORDER])
        record = dict(raw=raw, tensor="gate", raw_sha256="a"*64, x_sha256="b"*64, y_sha256=["c"*64]*2,
                      summary=intel_session.timings(raw)["summary"], rows=4096, width=2048, batch=2,
                      warmups=16, compared=8192, cpu_checked=128, cpu_max_abs_error=0.,
                      raw_weight_bytes=4096*432, packed_weight_bytes=4096*528)
        self.path.write_text(json.dumps(record))
        session.validate_probe(self.path, {})
        for key, value in (("y_sha256", ["a"*64, "b"*64]), ("cpu_checked", 0), ("summary", {})):
            self.path.write_text(json.dumps(dict(record, **{key: value})))
            with self.assertRaises(ValueError):
                session.validate_probe(self.path, {})
