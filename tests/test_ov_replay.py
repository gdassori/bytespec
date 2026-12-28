"""Integration tests with a simulated runtime, never an actual NPU."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from speculative.depth import Forecast
from speculative.ov_replay import compare_openvino


PRIORS = [Forecast((0.99,) * k, 0, 100 + 15 * k, 0, 0, 100, 100, 100)
          for k in range(3)]


class FakeRuntime:
    """Record encoded calls and generate from a deterministic transition table."""

    def __init__(self):
        self.pipelines = []
        self.failure = None
        self.on_load = None

    def load(self, model, device):
        calls = []
        self.pipelines.append((model, device, calls))
        if self.on_load is not None:
            self.on_load()

        def generate(ids, **options):
            calls.append((ids, options))
            if self.failure is not None:
                raise self.failure
            token = ids[0][-1]
            output = []
            for _ in range(options["max_new_tokens"]):
                token = {1: 2, 2: 3, 3: 4, 4: 5, 5: 9, 8: 9}.get(token, 9)
                output.append(token)
                if token == options["eos_token_id"]:
                    break
            return SimpleNamespace(tokens=[output])

        return SimpleNamespace(generate=generate)

    def modules(self):
        return {
            "openvino_genai": SimpleNamespace(LLMPipeline=self.load),
            "openvino": SimpleNamespace(Tensor=lambda ids: ids),
            "numpy": SimpleNamespace(asarray=lambda ids, dtype: ids, int64="i64"),
        }


class OpenVINOReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "draft"
        self.model.mkdir()
        self.target = Path(tmp.name) / "target.json"
        self.target.write_bytes(b"synthetic-tokenizer")
        (self.model / "tokenizer.json").write_bytes(self.target.read_bytes())
        self.manifest = dict(
            version=1, provenance="synthetic", target_revision="toy-target",
            tokenizer_sha256=hashlib.sha256(self.target.read_bytes()).hexdigest(),
            runtime="offline fixture", vocab_size=10, context_limit=8, eos=9,
            cases=[
                dict(id="good", workload="code", prompt=[1], continuation=[2, 3, 4, 5, 9], max_new_tokens=7),
                dict(id="bad", workload="math", prompt=[1], continuation=[8, 9], max_new_tokens=7),
                dict(id="edge", workload="prose", prompt=[1] * 6, continuation=[2, 3], max_new_tokens=7),
            ],
        )
        self.fake = FakeRuntime()
        patcher = patch.dict(sys.modules, self.fake.modules())
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_report(self, forecasts=PRIORS, **overrides):
        options = dict(fixed_depths=[1, 2], model=self.model, target_tokenizer=self.target,
                       device="NPU", drafter_revision="toy-draft",
                       drafter_runtime="simulated OpenVINO API", interval=None)
        options.update(overrides)
        return compare_openvino(json.dumps(self.manifest).encode(), forecasts, **options)

    def test_matched_policies_and_committed_prefix(self):
        report = self.run_report()
        self.assertEqual(report["drafter"]["requested_device"], "NPU")
        self.assertEqual(report["drafter"]["runtime"], "simulated OpenVINO API")
        self.assertEqual(report["provenance"], "synthetic")
        self.assertEqual(report["metric_kind"], "offline_greedy_trace_replay_modeled_costs")
        self.assertEqual(len(self.fake.pipelines), 9)
        rows = {(row["case_id"], row["policy"]): row for row in report["cases"]}
        self.assertEqual(rows["good", "fixed_2"]["accepted_tokens"], 4)
        self.assertEqual(rows["bad", "fixed_2"]["discarded_proposals"], 2)
        self.assertEqual(rows["edge", "fixed_2"]["requested_depths"], [1])
        for (model, device, calls), case in zip(self.fake.pipelines,
                [c for c in self.manifest["cases"] for _ in range(3)], strict=True):
            self.assertEqual((model, device), (str(self.model), "NPU"))
            self.assertTrue(calls)
            for ids, options in calls:
                prefix = ids[0]
                offset = len(prefix) - len(case["prompt"])
                self.assertEqual(prefix, case["prompt"] + case["continuation"][:offset])
                depth = options["max_new_tokens"]
                self.assertGreater(depth, 0)
                self.assertLess(depth, min(7 - offset, 8 - len(prefix)))
                self.assertEqual(options, dict(max_new_tokens=depth, do_sample=False, num_beams=1,
                                               num_return_sequences=1, echo=False, eos_token_id=9))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_never_load_for_empty_or_budget_clipped_cases(self):
        self.manifest["cases"] = [
            dict(id="empty", workload="code", prompt=[1], continuation=[], max_new_tokens=0),
            dict(id="one", workload="math", prompt=[1], continuation=[2], max_new_tokens=1),
            dict(id="context", workload="prose", prompt=[1] * 7, continuation=[2], max_new_tokens=7),
        ]
        report = self.run_report()
        self.assertEqual(self.fake.pipelines, [])
        self.assertEqual(len(report["cases"]), 12)
        for row in report["cases"]:
            self.assertEqual(row["proposed_tokens"], 0)

    def test_adaptive_zero_depth_does_not_load_or_share_pipeline(self):
        self.manifest["cases"] = self.manifest["cases"][:1]
        expensive = [Forecast((0.99,) * k, 0, 100 + 1000 * k, 0, 0, 100, 100, 100)
                     for k in range(3)]
        report = self.run_report(forecasts=expensive)
        self.assertEqual(len(self.fake.pipelines), 2)
        self.assertIsNot(self.fake.pipelines[0][2], self.fake.pipelines[1][2])
        rows = {row["policy"]: row for row in report["cases"]}
        self.assertEqual(rows["adaptive"]["requested_depths"], [0] * 5)
        self.assertEqual(rows["adaptive"]["proposed_tokens"], 0)
        self.assertGreater(rows["fixed_1"]["proposed_tokens"], 0)
        self.assertGreater(rows["fixed_2"]["proposed_tokens"], 0)

    def test_preflight_rejects_mismatch_and_invalid_device(self):
        with self.assertRaisesRegex(ValueError, "explicit CPU or NPU"):
            self.run_report(device="AUTO")
        self.target.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "fingerprints differ"):
            self.run_report()
        (self.model / "tokenizer.json").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "trace manifest"):
            self.run_report()
        self.assertEqual(self.fake.pipelines, [])

    def test_invalid_controller_does_not_load(self):
        with self.assertRaises(ValueError):
            self.run_report(interval=1)
        self.assertEqual(self.fake.pipelines, [])

    def test_runtime_failure_propagates_without_fallback(self):
        self.fake.failure = RuntimeError("simulated device error")
        for device in ("CPU", "NPU"):
            with self.subTest(device=device):
                self.fake.pipelines.clear()
                with self.assertRaisesRegex(RuntimeError, "simulated device error"):
                    self.run_report(device=device)
                self.assertEqual([p[1] for p in self.fake.pipelines], [device])

    def test_tokenizer_drift_between_loads(self):
        def change_tokenizer():
            self.target.write_bytes(b"changed")
            (self.model / "tokenizer.json").write_bytes(b"changed")
        self.fake.on_load = change_tokenizer
        with self.assertRaisesRegex(ValueError, "changed during replay"):
            self.run_report()
        self.assertEqual(len(self.fake.pipelines), 1)


if __name__ == "__main__":
    unittest.main()
