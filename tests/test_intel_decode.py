"""Offline receipt tests for matched iGPU greedy trials and the T3 probe."""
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
        self.result = dict(schema_version=6, seed=248044, target_backend="level_zero", kv="fp32",
                           method="greedy", vendor_id=0x8086, device_id=0x7d51, blocks=40,
                           vocabulary=248320, weight_bytes=11_807_281_152, pack_ns=1000, trials=[])
        self.result["routing"] = dict(fused_layers=40, removed_hadamards=120,
                                      removed_dispatches=240, skipped_groups=327680)
        self.trace = dict(frequency_hz=10**9, timestamp_bits=32)
        for arm, count in (("split", 320), ("fused", 80)):
            self.trace[arm] = dict(first_token=47, wall_ns=12500, dispatches=dict(other=1505, expert_gate_up=count),
                                   samples=[dict(token=i, queue_ns=970, begin_tick=i*1400, end_tick=i*1400+900,
                                                 ticks=dict(other=300, expert_gate_up=600))
                                            for i in range(8)])
        for arm in session.ORDER:
            seconds = 5 if arm == "split" else 4
            count = 1825 if arm == "split" else 1585
            self.result["trials"].append(dict(arm=arm, tokens=list(range(64)), elapsed_ns=seconds*10**9,
                                              tok_s=64/seconds, warm_ns=100, first_token=47,
                                              step_ns=[2000]*64, queue_ns=[1000]*64, submissions=64,
                                              dispatches=count*64))
        self.fingerprint = sha256(struct.pack("<65I", 47, *range(64))).hexdigest()

    def validate(self, cpu_matches=True):
        self.path.write_text(json.dumps(self.result))
        for i, trial in enumerate(self.result["trials"]):
            self.path.with_name(f"target-{i}.json").write_text(json.dumps(trial))
        self.path.with_name("routing.json").write_text(json.dumps(self.result["routing"]))
        self.path.with_name("trace.json").write_text(json.dumps(self.trace))
        report = dict(frequency_hz=10**9)
        with patch.object(session, "CPU_CONTROL_SHA256", self.fingerprint if cpu_matches else "0"*64):
            session.validate(self.path, 38*10**9, report)
        return report

    def test_full_graph_and_cpu_identity(self):
        report = self.validate()
        self.assertEqual(report["performance"]["median_tok_s"], dict(split=12.8, fused=16.))
        self.assertEqual(report["performance"]["speedup"], 1.25)
        self.assertEqual(report["median_stage_ns"]["fused"]["expert_gate_up"], 600)
        with self.assertRaisesRegex(ValueError, "CPU control"):
            self.validate(False)
        self.result["trials"][2]["tokens"][0] = 18
        with self.assertRaisesRegex(ValueError, "CPU control"):
            self.validate()
        self.result["trials"][2]["tokens"][0] = 0
        self.result["pack_ns"] = 3*10**9
        with self.assertRaisesRegex(ValueError, "Sequential"):
            self.validate()

    def test_reject_partial_or_impossible_gpu_evidence(self):
        for key, value in (("blocks", 39), ("vocabulary", 40960), ("device_id", 0x7d55),
                           ("weight_bytes", 123), ("npu", {}), ("trials", self.result["trials"][:2])):
            with self.subTest(key=key), patch.dict(self.result, {key: value}), self.assertRaises(ValueError):
                self.validate()
        trial = self.result["trials"][1]
        for key, value in (("arm", "split"), ("submissions", 63), ("dispatches", 1825*64), ("queue_ns", [2001]*64),
                           ("tok_s", 64), ("tokens", [False]*64)):
            with self.subTest(key=key), patch.dict(trial, {key: value}), self.assertRaises(ValueError):
                self.validate()

    def test_reject_inconsistent_savings_or_profile(self):
        sample = self.trace["fused"]["samples"][0]
        for record, changed in (
            (sample, {"token": 8}), (sample, {"queue_ns": 110}), (sample, {"queue_ns": 2**32}),
            (self.trace, {"frequency_hz": 5000000}),
            (self.trace["split"]["dispatches"], {"other": 1504, "expert_gate_up": 321}),
            (self.result["routing"], {"fused_layers": 39}),
            (self.result["routing"], {"skipped_groups": 983040}),
            (self.result["routing"], {"removed_hadamards": 100}),
        ):
            with self.subTest(change=changed), patch.dict(record, changed), self.assertRaises(ValueError):
                self.validate()

    def test_gpu_replay_preserves_ticks_across_wrap_and_clock_skew(self):
        samples = self.trace["fused"]["samples"]
        for sample in samples:
            for key in ("begin_tick", "end_tick"):
                sample[key] = (sample[key]-550) % 2**32
        samples[0]["queue_ns"] = 897
        clocks = self.validate()["replay_clocks"]["fused"]
        self.assertEqual(clocks["nominal_overruns"], [0])
        self.assertEqual((clocks["device_ticks"], clocks["span_ticks"]), (7200, 10700))
        for record, changed in (
                (samples[1], {"end_tick": samples[1]["end_tick"]+1}),
                (samples[1], {"begin_tick": 100, "end_tick": 1000}),
                (samples[1], {"begin_tick": True}),
                (self.trace["fused"], {"wall_ns": 10000}),
                (self.trace["fused"], {"wall_ns": 2**32})):
            with self.subTest(change=changed), patch.dict(record, changed), self.assertRaises(ValueError):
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

            def bs_reset(self, engine, address, length, variant):
                self.variant = variant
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
        target.counts = {intel_worker.SPLIT: 1825, intel_worker.FUSED: 1585}
        for arm in session.ORDER:
            trial = target.measure(arm)
            self.assertEqual(trial["dispatches"], target.counts[lib.variant]*64)
            self.assertEqual(lib.variant, intel_worker.SPLIT if arm == "split" else intel_worker.FUSED)
            self.assertEqual(trial["tokens"], list(range(3, 67)))
            self.assertEqual(trial["submissions"], 64)
            self.assertEqual(trial["first_token"], 2)
        self.assertEqual(lib.resets, 8)

    def test_profile_uses_global_timestamp_width_and_replays_prefix(self):
        from types import SimpleNamespace
        from array import array
        import ctypes as ct
        from unittest.mock import Mock

        lib = Mock()
        lib.bs_record.return_value = 0

        def stamp(engine, stamps, count):
            self.assertEqual(count, 3)
            stamps[:] = ((1 << 32)-27, 10, 41)

        lib.bs_timestamps.side_effect = stamp
        target = intel_worker.Target(lib, None, SimpleNamespace(arena=array("f", [1])), None, (0, 0, 0, 16, 32))
        target.labels = {intel_worker.SPLIT: ["a", "b"]}
        target.programs = {intel_worker.SPLIT: (ct.c_uint32 * 2)()}
        target.step = Mock(side_effect=[(i, 100) for i in range(9)])
        profile = target.trace(intel_worker.SPLIT, intel_worker.TRACE_SPLIT)
        self.assertEqual(profile["samples"][-1], dict(token=8, queue_ns=100, begin_tick=2**32-27,
                                                       end_tick=41, ticks={"a": 37, "b": 31}))
        self.assertEqual(lib.bs_timestamps.call_count, 8)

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
