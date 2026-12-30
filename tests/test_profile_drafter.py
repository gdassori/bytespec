"""Offline controls for the profiling harness; fake timings are not evidence."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from speculative.export_identity import fingerprint_export
from speculative.profile_drafter import main, profile
from speculative.trace_manifest import TraceCase


class DraftProfileTests(unittest.TestCase):
    def setUp(self):
        self.manifest = SimpleNamespace(
            cases=(TraceCase("a", "code", (1, 2), (3, 4, 5, 6), 4),),
            context_limit=6, vocab_size=10, eos=9)
        self.calls = []
        self.tick = 0

    def clock(self):
        self.tick += 1
        return float(self.tick)

    def factory(self, device):
        def propose(prefix, depth, remaining):
            self.calls.append((device, prefix, depth, remaining))
            k = min(depth, remaining - 1)
            tokens = (3, 4, 5, 6)[len(prefix) - 2:][:k]
            if device == "NPU":
                return (8,) + tokens[1:]
            return tokens
        return SimpleNamespace(propose=propose)

    def run_profile(self, **overrides):
        config = dict(devices=("CPU", "NPU"), depths=(1, 4), offsets=(0, 2, 3),
                      repeats=2, warmup=1, clock=self.clock)
        config.update(overrides)
        return profile(self.manifest, self.factory, **config)

    def test_matched_prefixes_budget_and_acceptance(self):
        report = self.run_profile()
        self.assertFalse(report["execution_verified"])
        self.assertEqual(len(report["comparisons"]), 4)
        self.assertTrue(all(not row["token_parity"] for row in report["comparisons"]))
        for device, result in report["results"].items():
            self.assertEqual(result["pipeline_load_seconds"], 1)
            self.assertEqual(len(result["rows"]), 4)
            for row in result["rows"]:
                self.assertEqual(row["sample_seconds"], [1, 1])
                self.assertEqual(row["median_seconds"], 1)
                self.assertEqual(row["effective_depth"],
                                 min(row["depth"], row["remaining"] - 1))
                self.assertEqual(row["accepted_prefix_tokens"],
                                 row["effective_depth"] if device == "CPU" else 0)
        cpu = [c[1:] for c in self.calls if c[0] == "CPU"]
        npu = [c[1:] for c in self.calls if c[0] == "NPU"]
        self.assertEqual(cpu, npu)
        self.assertEqual(len(cpu), 16)

    def test_depth_consistency_separates_clipped_requests(self):
        report = self.run_profile(devices=("CPU",), depths=(4, 1, 2), offsets=(0, 2))
        audit = report["results"]["CPU"]["depth_consistency"]
        self.assertEqual(audit["status"], "no_mismatch_observed")
        self.assertEqual(audit["cross_depth_pairs"], 3)
        self.assertEqual(audit["cross_depth_mismatches"], 0)
        self.assertEqual(audit["equal_effective_depth_pairs"], 3)
        self.assertEqual(audit["equal_effective_depth_mismatches"], 0)
        self.assertTrue(all(p["prefix_match"] for p in audit["pairs"]))
        self.assertTrue(all(p["first_mismatch_index"] is None for p in audit["pairs"]))

    def test_depth_consistency_detects_device_specific_divergence(self):
        def factory(device):
            def propose(prefix, depth, remaining):
                k = min(depth, remaining - 1)
                tokens = (3, 4, 5)[:k]
                if device == "NPU" and k == 3:
                    return (3, 8, 5)
                return tokens
            return SimpleNamespace(propose=propose)
        self.factory = factory
        report = self.run_profile(depths=(2, 3), offsets=(0,))
        cpu = report["results"]["CPU"]["depth_consistency"]
        npu = report["results"]["NPU"]["depth_consistency"]
        self.assertEqual(cpu["status"], "no_mismatch_observed")
        self.assertEqual(npu["status"], "mismatch")
        self.assertEqual(npu["cross_depth_mismatches"], 1)
        self.assertEqual(npu["pairs"][0]["first_mismatch_index"], 1)
        self.assertEqual(npu["pairs"][0]["compared_tokens"], 2)

    def test_depth_consistency_eos_is_valid_shared_prefix(self):
        self.factory = lambda device: SimpleNamespace(propose=lambda *args: (9,))
        audit = self.run_profile(devices=("CPU",), depths=(1, 3), offsets=(0,)
                                 )["results"]["CPU"]["depth_consistency"]
        self.assertEqual(audit["status"], "no_mismatch_observed")
        self.assertEqual(audit["pairs"][0]["compared_tokens"], 1)

    def test_depth_consistency_insufficient_coverage_and_clipping_failure(self):
        config = dict(devices=("CPU",), depths=(2, 4), offsets=(2,))
        audit = self.run_profile(**config)["results"]["CPU"]["depth_consistency"]
        self.assertEqual(audit["status"], "insufficient_cross_depth_coverage")
        self.assertEqual(audit["cross_depth_pairs"], 0)
        self.assertEqual(audit["equal_effective_depth_pairs"], 1)
        self.factory = lambda device: SimpleNamespace(
            propose=lambda prefix, depth, remaining: (5 if depth == 2 else 8,))
        audit = self.run_profile(**config)["results"]["CPU"]["depth_consistency"]
        self.assertEqual(audit["status"], "mismatch")
        self.assertEqual(audit["equal_effective_depth_mismatches"], 1)
        self.assertEqual(audit["pairs"][0]["first_mismatch_index"], 0)

    def test_invalid_configuration_precedes_factory(self):
        for config in ({"devices": ("AUTO",)}, {"devices": ("CPU", "CPU")},
                       {"depths": (0,)}, {"offsets": (3,)}, {"repeats": 0},
                       {"warmup": -1}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.run_profile(**config)
        self.assertEqual(self.calls, [])

    def test_early_eos_and_unexpected_short_output(self):
        self.factory = lambda device: SimpleNamespace(propose=lambda *args: (9,))
        result = self.run_profile(devices=("CPU",), depths=(4,), offsets=(0,))
        row = result["results"]["CPU"]["rows"][0]
        self.assertEqual(row["proposal"], [9])
        self.assertEqual(row["accepted_prefix_tokens"], 0)
        self.factory = lambda device: SimpleNamespace(propose=lambda *args: (3,))
        with self.assertRaisesRegex(RuntimeError, "Invalid proposal"):
            self.run_profile(devices=("CPU",), depths=(4,), offsets=(0,))

    def test_nondeterminism_rejected(self):
        proposals = iter(((3,), (4,)))
        self.factory = lambda device: SimpleNamespace(propose=lambda *args: next(proposals))
        with self.assertRaisesRegex(RuntimeError, "Non-deterministic"):
            self.run_profile(devices=("CPU",), depths=(1,), offsets=(0,))

    def test_cli_rejects_missing_device_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            tokenizer = model / "tokenizer.json"
            tokenizer.write_bytes(b"fixture")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "version": 1, "provenance": "synthetic",
                "target_revision": "fixture", "runtime": "fake",
                "tokenizer_sha256": sha256(b"fixture").hexdigest(),
                "vocab_size": 10, "context_limit": 6, "eos": 9,
                "cases": [{"id": "a", "workload": "code", "prompt": [1, 2],
                           "continuation": [3, 4, 5, 6], "max_new_tokens": 4}]
            }))
            output = root / "report.json"
            argv = ["profile_drafter", "--manifest", str(manifest),
                    "--model", str(model), "--model-revision", "fixture",
                    "--target-tokenizer", str(tokenizer), "--output", str(output)]
            fake_ov = SimpleNamespace(Core=lambda: SimpleNamespace(available_devices=["CPU"]))
            with (patch.object(sys, "argv", argv),
                  patch.dict(sys.modules, {"openvino": fake_ov}),
                  patch("speculative.profile_drafter.importlib.metadata.version",
                        return_value="fake"),
                  patch("speculative.profile_drafter.load_drafter") as load):
                self.assertEqual(main(), 2)
                load.assert_not_called()
            report = json.loads(output.read_text())
            self.assertIn("Requested device unavailable: NPU", report["error"])
            self.assertFalse(report["execution_verified"])

    def test_cli_export_identity_gates(self):
        for mode in ("match", "mismatch", "mutation"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model = root / "model"
                model.mkdir()
                tokenizer = model / "tokenizer.json"
                tokenizer.write_bytes(b"fixture")
                weights = model / "openvino_model.bin"
                weights.write_bytes(b"weights")
                identity = fingerprint_export(model)
                manifest = root / "manifest.json"
                manifest.write_text(json.dumps({
                    "version": 1, "provenance": "synthetic",
                    "target_revision": "fixture", "runtime": "fake",
                    "tokenizer_sha256": sha256(b"fixture").hexdigest(),
                    "vocab_size": 10, "context_limit": 6, "eos": 9,
                    "cases": [{"id": "a", "workload": "code", "prompt": [1, 2],
                               "continuation": [3, 4, 5, 6], "max_new_tokens": 4}]
                }))
                output = root / "report.json"
                argv = ["profile_drafter", "--manifest", str(manifest),
                        "--model", str(model), "--model-revision", "fixture",
                        "--target-tokenizer", str(tokenizer), "--output", str(output),
                        "--expected-export-sha256",
                        "0" * 64 if mode == "mismatch" else identity["sha256"],
                        "--devices", "CPU", "--depths", "1", "--offsets", "0",
                        "--warmup", "0", "--repeats", "1"]
                fake_ov = SimpleNamespace(
                    Core=lambda: SimpleNamespace(available_devices=["CPU"]))

                def load(*args, **kwargs):
                    if mode == "mutation":
                        weights.write_bytes(b"changed")
                    return self.factory("CPU")

                with (patch.object(sys, "argv", argv),
                      patch.dict(sys.modules, {"openvino": fake_ov}),
                      patch("speculative.profile_drafter.importlib.metadata.version",
                            return_value="fake"),
                      patch("speculative.profile_drafter.load_drafter",
                            side_effect=load) as loader):
                    self.assertEqual(main(), 0 if mode == "match" else 2)
                    self.assertEqual(loader.call_count, 0 if mode == "mismatch" else 1)
                report = json.loads(output.read_text())
                self.assertEqual(report["export_identity"], identity)
                self.assertEqual(report["export_identity_rechecked"], mode == "match")
                self.assertFalse(report["execution_verified"])
                if mode == "mutation":
                    self.assertIn("Export changed", report["error"])

    def test_invalid_clock_rejected_at_each_phase(self):
        # One request: load, first call, warmup, and two repeated calls.
        config = dict(devices=("CPU",), depths=(1,), offsets=(0,))
        for phase in range(5):
            for bad_end in (float("nan"), float("inf"), -1, True, None):
                ticks = list(range(10))
                ticks[2 * phase + 1] = bad_end
                with self.subTest(phase=phase, bad_end=bad_end):
                    with self.assertRaisesRegex(ValueError, "clock"):
                        self.run_profile(**config, clock=iter(ticks).__next__)

    def test_invalid_clock_start_and_overflowing_interval(self):
        for start, end in ((False, 1), (float("nan"), 1), (-1e308, 1e308)):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "clock"):
                self.run_profile(clock=iter((start, end)).__next__)

    def test_zero_and_negative_origin_clocks_are_valid(self):
        config = dict(devices=("CPU",), depths=(1,), offsets=(0,))
        report = self.run_profile(**config, clock=lambda: -10.0)
        self.assertEqual(report["results"]["CPU"]["pipeline_load_seconds"], 0)
        self.assertEqual(report["results"]["CPU"]["rows"][0]["median_seconds"], 0)

    def test_warm_median_does_not_overflow(self):
        ticks = [0, 1, 2, 3, 4, 5, 0, 1e308, 0, 1e308]
        report = self.run_profile(devices=("CPU",), depths=(1,), offsets=(0,),
                                  clock=iter(ticks).__next__)
        self.assertEqual(report["results"]["CPU"]["rows"][0]["median_seconds"], 1e308)
        json.dumps(report, allow_nan=False)

    def test_factory_failure_propagates(self):
        def fail(device):
            raise RuntimeError("Unavailable device")
        self.factory = fail
        with self.assertRaisesRegex(RuntimeError, "Unavailable device"):
            self.run_profile()


if __name__ == "__main__":
    unittest.main()
