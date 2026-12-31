"""Receipt checks for the separate Vulkan implementation."""
import json
import unittest
from unittest.mock import patch

from benchmarks.tqwen.fixed_kv_session import compare


class FixedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(build_commit="7e92780", n_threads=6, n_gpu_layers=99, devices="Vulkan0",
                        load_mode="mmap", type_k="f16", type_v="f16", n_prompt=0, n_gen=64,
                        n_depth=0, no_kv_offload=False, n_cpu_moe=0, embeddings=False,
                        backends="Vulkan", gpu_info="Intel(R)", samples_ns=[5000000100]*4)
        self.trial = dict(seed=248044, first_token=12, tokens=list(range(64)), inputs=list(range(64)),
                          elapsed_ns=4000000000, warm_ns=10, step_ns=[62500000]*64)
        self.prefix = self.trial.copy()

    def check(self, layers="42/42", count=4):
        log = f"offloaded {layers} layers to GPU\n" + ("BYTESPEC_FIXED_KV " + json.dumps(self.trial) + "\n")*count
        return compare([self.row], log, self.prefix, {"median_tok_s": {"fp16": 12}}, 22*10**9)

    def test_timing_does_not_include_seed_or_logging(self):
        matched = self.check()
        self.assertEqual(matched["median_tok_s"], 16)
        self.assertEqual(matched["ratio_intel_to_vulkan"], .75)
        self.assertEqual(matched["prediction_parity"][0]["matched"], 65)
        self.trial["first_token"] = 13
        self.assertEqual(self.check()["prediction_parity"][0], {"matched": 64, "first_difference": 0})

    def test_reject_invalid_reference(self):
        for row, change in (
            (self.row, {"type_v": "f32"}), (self.row, {"type_k": "f32"}),
            (self.row, {"samples_ns": [4000000000]*4}), (self.row, {"no_kv_offload": True}),
            (self.trial, {"inputs": [2]*64}), (self.trial, {"tokens": [False]*64}),
            (self.trial, {"elapsed_ns": 100}), (self.trial, {"seed": 0}),
        ):
            with self.subTest(change=change), patch.dict(row, change), self.assertRaises(ValueError):
                self.check()
        with self.assertRaises(ValueError):
            self.check("40/42")
        with self.assertRaises(ValueError):
            self.check(count=3)
