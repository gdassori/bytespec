"""Offline controls using only fake proposals and clocks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from speculative.profile_drafter import profile
from speculative.summarize_draft_profile import main, summarize
from speculative.trace_manifest import load_manifest


class DraftSummaryTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.dumps(dict(
            version=1, provenance="synthetic", target_revision="fixture", runtime="fake",
            tokenizer_sha256="a" * 64, vocab_size=10, context_limit=8, eos=9,
            cases=[dict(id=str(i), workload=workload, prompt=[i], continuation=tokens,
                        max_new_tokens=4)
                   for i, (workload, tokens) in enumerate([
                       ("code", [3, 4, 5, 6]), ("code", [3, 9]), ("math", [3, 4, 5, 6])
                   ])])).encode()
        self.manifest = load_manifest(self.raw)
        config = dict(devices=["CPU", "NPU"], depths=[3, 8], offsets=[0, 2],
                      warmup=0, repeats=3)

        def factory(device):
            def propose(prefix, depth, remaining):
                if device == "NPU":
                    return (9,)
                if prefix[0] == 1:
                    return (3, 9)
                return (3, 8, 5)[:remaining - 1]
            return SimpleNamespace(propose=propose)

        self.report = profile(self.manifest, factory, clock=lambda: 0, **config)
        self.report.update(
            schema_version=1, type="matched_draft_profile", status="ok",
            config=dict(config, model_revision="fake"), model_revision="fake",
            manifest_sha256=self.manifest.source_sha256, trace_provenance="synthetic",
            tokenizer_sha256=self.manifest.tokenizer_sha256,
            export_identity_rechecked=True, export_identity={"sha256": "b" * 64})

    def summary(self, report=None):
        return summarize(json.dumps(report or self.report).encode(), self.manifest)

    def test_censor_mismatch_tail_and_matched_eos(self):
        results = self.summary()["results"]
        cpu, npu = results["CPU"][2], results["NPU"][2]
        self.assertEqual(cpu["contexts"], 2)
        self.assertEqual(cpu["conditional_positions"], [
            dict(position=1, reached=2, accepted=2, acceptance=1.0),
            dict(position=2, reached=2, accepted=1, acceptance=0.5),
            dict(position=3, reached=0, accepted=0, acceptance=None)])
        self.assertEqual(npu["conditional_positions"][0]["acceptance"], 0)
        self.assertEqual(npu["conditional_positions"][1]["reached"], 0)

    def test_clipped_depths_workloads_and_timing_weights(self):
        for row in self.report["results"]["CPU"]["rows"]:
            if row["case"] == "0":
                row.update(first_call_seconds=10, median_seconds=5, sample_seconds=[1, 5, 11])
        groups = self.summary()["results"]["CPU"]
        self.assertEqual([(g["workload"], g["effective_depth"], g["requested_depth"])
                          for g in groups],
                         [(w, k, d) for w in ("code", "math") for k in (1, 3) for d in (3, 8)])
        self.assertEqual(groups[0]["contexts"], 1)
        self.assertEqual(groups[0]["conditional_positions"][0]["accepted"], 0)
        self.assertEqual(groups[2]["median_first_call_seconds"], 5)
        self.assertEqual(groups[2]["median_warm_seconds"], 2.5)

    def test_reject_mismatched_evidence(self):
        for key, value in (("type", "other"), ("schema_version", True), ("status", "error"),
                           ("execution_verified", True), ("timing_scope", "device"),
                           ("manifest_sha256", "0" * 64), ("tokenizer_sha256", "c" * 64),
                           ("trace_provenance", "recorded_sequential_greedy"),
                           ("export_identity_rechecked", False), ("model_revision", "changed")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.summary(dict(self.report, **{key: value}))
        with self.assertRaises(ValueError):
            summarize(json.dumps(self.report).encode(), load_manifest(self.raw + b"\n"))

    def test_reject_invalid_revision_and_export_pin(self):
        for revision in (" ", None, {}):
            report = deepcopy(self.report)
            report["config"]["model_revision"] = report["model_revision"] = revision
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                self.summary(report)
        self.report["config"]["expected_export_sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            self.summary()

    def test_reject_missing_or_duplicate_requests(self):
        for mode in ("missing", "duplicate", "device"):
            report = deepcopy(self.report)
            rows = report["results"]["CPU"]["rows"]
            if mode == "device":
                del report["results"]["NPU"]
            elif mode == "missing":
                rows.pop()
            else:
                rows[0] = rows[-1]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.summary(report)

    def test_recheck_row_evidence(self):
        for key, value in (("accepted_prefix_tokens", 3), ("proposal", [3]),
                           ("proposal", [3, 9, 5]), ("proposal", [3, 10, 5]),
                           ("remaining", 3), ("prefix_tokens", True), ("effective_depth", 2),
                           ("first_call_seconds", -1), ("median_seconds", 1),
                           ("sample_seconds", [0, float("nan"), 0]), ("sample_seconds", [0])):
            report = deepcopy(self.report)
            row = next(r for r in report["results"]["CPU"]["rows"]
                       if r["case"] == "0" and r["offset"] == 0)
            row[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.summary(report)

    def test_cli_binds_source_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace, source, output = (Path(tmp) / p for p in ("trace", "profile", "summary"))
            trace.write_bytes(self.raw)
            source.write_text(json.dumps(self.report))
            with patch.object(sys, "argv", ["summary", "--manifest", str(trace),
                                           "--profile", str(source), "--output", str(output)]):
                main()
                result = json.loads(output.read_text())
                self.assertEqual(result["profile_sha256"], sha256(source.read_bytes()).hexdigest())
                self.assertFalse(result["execution_verified"])
                self.assertEqual(result["trace_provenance"], "synthetic")
                output.write_text("prior run")
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    main()
                self.assertEqual(output.read_text(), "prior run")
