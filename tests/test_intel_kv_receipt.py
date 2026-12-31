"""Offline receipts for same-prefix Intel KV timings."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_kv


class KVReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "kv.json"
        self.reference = dict(first_token=47, tokens=list(range(64)))
        self.trials = []
        self.data = dict(active_kv_bytes=dict(fp32=2_662_400, fp16=1_331_200), trials=self.trials)
        start = 1_000_000_000
        for arm in ("fp32", "fp16", "fp16", "fp32") * 2:
            seconds = 5 if arm == "fp32" else 4
            self.trials.append(dict(arm=arm, inputs=[47, *range(63)], first_token=47,
                                    tokens=list(range(64)), step_ns=[2000]*64, queue_ns=[1000]*64,
                                    warm_ns=100, start_ns=start, elapsed_ns=seconds*10**9,
                                    tok_s=64/seconds, submissions=64, dispatches=1585*64))
            start += seconds*10**9 + 1000

    def validate(self):
        self.path.write_text(json.dumps(self.data))
        return intel_kv.validate(self.path, self.reference, 1585)

    def test_fixed_prefix_rate_and_budget(self):
        result = self.validate()
        self.assertTrue(result["matches_fp32"])
        self.assertIsNone(result["first_difference"])
        self.assertEqual(result["active_kv_bytes"], self.data["active_kv_bytes"])
        self.assertEqual(result["total_ns"], 36*10**9 + 800)
        self.assertEqual(result["median_tok_s"], dict(fp32=12.8, fp16=16))
        self.assertEqual(result["tok_s"], dict(fp32=[12.8]*4, fp16=[16.0]*4))
        self.assertEqual(result["speedup"], 1.25)
        self.assertEqual(result["sha256"], sha256(self.path.read_bytes()).hexdigest())

    def test_divergent_predictions_keep_fixed_workload_speedup(self):
        for trial in self.trials:
            if trial["arm"] == "fp16":
                trial["tokens"][3:5] = [90, 91]
        result = self.validate()
        self.assertFalse(result["matches_fp32"])
        self.assertFalse(result["greedy"])
        self.assertEqual(result["method"], "fixed_inputs")
        self.assertEqual(result["first_difference"], dict(index=4, expected=3, actual=90))
        self.assertEqual(result["speedup"], 1.25)
        self.trials[1]["inputs"][4] = 90
        with self.assertRaisesRegex(ValueError, "fixed reference"):
            self.validate()

    def test_warmup_and_repeatability_cover_every_prediction(self):
        for trial in self.trials:
            if trial["arm"] == "fp16":
                trial["first_token"] = 99
        self.assertEqual(self.validate()["first_difference"], dict(index=0, expected=47, actual=99))
        for index, changes, error in (
            (0, {"first_token": 1}, "FP32"),
            (7, {"tokens": [*range(63), 13]}, "FP32"),
            (5, {"first_token": 47}, "repeatable"),
            (6, {"tokens": [*range(63), 13]}, "repeatable"),
        ):
            with self.subTest(index=index), patch.dict(self.trials[index], changes), self.assertRaisesRegex(
                    ValueError, error):
                self.validate()

    def test_invalid_schedule_geometry_or_prefix(self):
        for changed in ({"trials": self.trials[:-1]}, {"greedy": True},
                        {"active_kv_bytes": {"fp32": 2_662_400, "fp16": 1_331_200.0}},
                        {"active_kv_bytes": {"fp32": 2_662_400, "fp16": 2_662_400}}):
            with self.subTest(field=next(iter(changed))), patch.dict(self.data, changed), self.assertRaises(ValueError):
                self.validate()
        for key, value in (("arm", "fp32"), ("extra", 0), ("first_token", 248320),
                           ("inputs", [47, False, *range(1, 63)]), ("inputs", list(range(64))),
                           ("inputs", [47, *range(64)]), ("tokens", [False, *range(1, 64)])):
            with self.subTest(field=key), patch.dict(self.trials[1], {key: value}), self.assertRaises(ValueError):
                self.validate()

    def test_invalid_times_and_work(self):
        for key, value in (("submissions", 63), ("dispatches", 1584*64), ("tok_s", 32),
                           ("start_ns", 6*10**9+99), ("warm_ns", True), ("elapsed_ns", 0),
                           ("step_ns", [10**9]*64), ("step_ns", [2000]*63),
                           ("queue_ns", [2001]*64), ("queue_ns", [True]*64)):
            with self.subTest(field=key), patch.dict(self.trials[1], {key: value}), self.assertRaises(ValueError):
                self.validate()


class KVLayoutTests(unittest.TestCase):
    def test_contiguous_half_caches_and_unmodified_control(self):
        from benchmarks.native_runtime.intel_graph import ATTENTION, ROTATE
        from benchmarks.native_runtime.intel_schedule import compact_kv
        pairs = []
        for layer in range(10):
            key = layer * 66560
            pairs.extend([(ROTATE, 18, 1, 1, [1, 2, 3, 4, 5, 6, key, key+33280, 256, 16, 2, 64, 7, 8], None),
                          (ATTENTION, 16, 1, 1, [6, 1, key, key+33280, 9, 256, 16, 2], None)])
        half = compact_kv(pairs)
        for i in range(0, len(pairs), 2):
            self.assertEqual(half[i][4][6:8], half[i+1][4][2:4])
            self.assertEqual(half[i][4][7]-half[i][4][6], 16640)
            self.assertEqual(pairs[i][4][7]-pairs[i][4][6], 33280)
            self.assertEqual((half[i][4][14], half[i+1][4][8]), (1, 1))
        with self.assertRaises(ValueError):
            compact_kv(pairs[:-2])
        pairs[1][4][2] += 1
        with self.assertRaises(ValueError):
            compact_kv(pairs)

    def test_greedy_is_independent_of_forced_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "greedy.json"
            ref = dict(first_token=10, tokens=list(range(64)))
            trials = [dict(arm="fp16", **ref, warm_ns=1, elapsed_ns=6400, tok_s=10**7, step_ns=[99]*64,
                           queue_ns=[98]*64, dispatches=1585*64, submissions=64, start_ns=start)
                      for start in (10, 6500)]
            path.write_text(json.dumps(trials))
            self.assertTrue(intel_kv.validate_greedy(path, ref, 1585, 8, 13000)["matches_fp32"])
            with self.assertRaises(ValueError):
                intel_kv.validate_greedy(path, ref, 1585, 8, 12000)
            trials[1]["first_token"] = 1
            path.write_text(json.dumps(trials))
            with self.assertRaises(ValueError):
                intel_kv.validate_greedy(path, ref, 1585, 8, 13000)
