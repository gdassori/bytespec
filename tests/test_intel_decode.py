"""Offline receipt tests for the Level Zero target, pair verifier and T3 probe."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import decode_session as session, intel_session, intel_worker
from test_decode_session import evidence


class IntelDecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "decode.json"
        self.result = evidence()
        self.result.update(schema_version=4, target_backend="level_zero", pack_ns=1000)
        for key in ("target", "verified"):
            profile = self.result[key]["profile"]
            rounds = profile.pop("vulkan")["submissions"]
            profile.update(level_zero=dict(vendor_id=0x8086, device_id=0x7d51, blocks=40,
                                           vocabulary=248320, weight_bytes=11_807_281_152,
                                           submissions=rounds, dispatches=1825*rounds,
                                           queue_ns=[1000]*rounds))
        self.fingerprint = sha256(struct.pack("<65I", 47, *range(64))).hexdigest()

    def validate(self, cpu_matches=True):
        self.path.write_text(json.dumps(self.result))
        self.path.with_name("target-control.json").write_text(json.dumps(self.result["target"]))
        with patch.object(session, "CPU_CONTROL_SHA256", self.fingerprint if cpu_matches else "0"*64):
            return session.validate(self.path, 14*10**9, level_zero=True)

    def test_full_graph_and_cpu_identity(self):
        self.validate()
        with self.assertRaisesRegex(ValueError, "CPU control"):
            self.validate(False)
        with self.assertRaises(ValueError):
            session.validate(self.path, 14*10**9)
        self.result["pack_ns"] = 3*10**9
        with self.assertRaisesRegex(ValueError, "Sequential"):
            self.validate()

    def test_reject_partial_or_impossible_gpu_evidence(self):
        gpu = self.result["verified"]["profile"]["level_zero"]
        for key, value in (("blocks", 39), ("submissions", 64), ("dispatches", 40),
                           ("vocabulary", 40960), ("device_id", 0x7d55),
                           ("weight_bytes", 10**10), ("queue_ns", [10**9]*gpu["submissions"])):
            with self.subTest(key=key), patch.dict(gpu, {key: value}), self.assertRaises(ValueError):
                self.validate()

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
