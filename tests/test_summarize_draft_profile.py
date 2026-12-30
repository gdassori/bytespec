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

    def test_pipeline_load_times_preserved_separately(self):
        self.report["results"]["CPU"]["pipeline_load_seconds"] = 3.25
        self.report["results"]["NPU"]["pipeline_load_seconds"] = 9
        self.assertEqual(self.summary()["pipeline_load_seconds"], {"CPU": 3.25, "NPU": 9})
        del self.report["results"]["NPU"]
        self.report["config"]["devices"] = ["CPU"]
        self.assertEqual(self.summary()["pipeline_load_seconds"], {"CPU": 3.25})

    def test_pipeline_load_timing_requires_valid_evidence(self):
        for bad in (True, -1, float("nan"), float("inf"), None, "1"):
            report = deepcopy(self.report)
            report["results"]["CPU"]["pipeline_load_seconds"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.summary(report)
        del self.report["results"]["CPU"]["pipeline_load_seconds"]
        with self.assertRaises(ValueError):
            self.summary()

    def test_even_sample_median_overflow_control(self):
        self.report["config"]["repeats"] = 2
        for result in self.report["results"].values():
            for row in result["rows"]:
                row.update(sample_seconds=[1e308, 1e308], median_seconds=1e308)
        summary = self.summary()
        json.dumps(summary, allow_nan=False)
        self.assertTrue(all(g["median_warm_seconds"] == 1e308
                            for g in summary["results"]["CPU"]))
        self.report["results"]["CPU"]["rows"][0]["median_seconds"] = 1
        with self.assertRaises(ValueError):
            self.summary()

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

    def test_paired_devices_recompute_by_request_not_producer_order(self):
        report = self.report
        cpu = report["results"]["CPU"]["rows"]
        npu = report["results"]["NPU"]["rows"]
        # Three matched outputs, one with an unusable zero timing. All
        # remaining requests deliberately diverge despite positive timings.
        for i, (a, b) in enumerate(zip(cpu, npu, strict=True)):
            self.assertEqual((a["case"], a["offset"], a["depth"]),
                             (b["case"], b["offset"], b["depth"]))
            for row, seconds in ((a, 4), (b, 2)):
                row.update(median_seconds=seconds, sample_seconds=[seconds] * 3)
            if i < 3:
                b.update(proposal=a["proposal"],
                         accepted_prefix_tokens=a["accepted_prefix_tokens"])
            if i == 1:
                a.update(median_seconds=1, sample_seconds=[1] * 3)
            if i == 2:
                b.update(median_seconds=0, sample_seconds=[0] * 3)
        npu.reverse()
        report["comparisons"] = []  # Derived producer data is not trusted.
        pairs = self.summary()["paired_devices"]
        self.assertEqual(pairs["matched_requests"], len(cpu))
        self.assertEqual(pairs["identical_proposals"], 3)
        self.assertEqual(pairs["divergent_proposals"], len(cpu) - 3)
        self.assertEqual(pairs["usable_timing_pairs"], 2)
        self.assertEqual(pairs["identical_proposals_without_ratio"], 1)
        self.assertEqual(pairs["median_cpu_over_npu_warm_ratio"], 1.25)
        self.assertEqual(pairs["npu_faster_pairs"], 1)
        self.assertEqual(pairs["cpu_faster_pairs"], 1)
        self.assertEqual(pairs["equal_timing_pairs"], 0)
        self.assertTrue(all(p["cpu_over_npu_warm_ratio"] is None
                            for p in pairs["pairs"] if not p["token_parity"]))

    def test_paired_timing_groups_preserve_workloads_and_clipped_depths(self):
        cpu = self.report["results"]["CPU"]["rows"]
        npu = self.report["results"]["NPU"]["rows"]
        for a, b in zip(cpu, npu, strict=True):
            if a["offset"] == 0 and a["depth"] == 3 and a["case"] in ("0", "1"):
                b.update(proposal=a["proposal"],
                         accepted_prefix_tokens=a["accepted_prefix_tokens"])
                left, right = (1, 1) if a["case"] == "0" else (100, 25)
            elif a["case"] == "2" and a["offset"] == 0 and a["depth"] == 8:
                b.update(proposal=a["proposal"],
                         accepted_prefix_tokens=a["accepted_prefix_tokens"])
                left, right = 2, 0
            else:
                left, right = 99, 1
            for row, seconds in ((a, left), (b, right)):
                row.update(median_seconds=seconds, sample_seconds=[seconds] * 3)
        npu.reverse()
        paired = self.summary()["paired_devices"]
        groups = {(g["workload"], g["effective_depth"], g["requested_depth"]): g
                  for g in paired["groups"]}
        self.assertEqual(len(groups), 8)
        code = groups["code", 3, 3]
        self.assertEqual(code["identical_proposals"], 2)
        self.assertEqual(code["median_cpu_over_npu_warm_ratio"], 2.5)
        self.assertAlmostEqual(code["summed_cpu_over_npu_warm_ratio"], 101 / 26)
        self.assertEqual(groups["code", 3, 8]["identical_proposals"], 0)
        self.assertEqual(groups["math", 3, 8]["identical_proposals_without_ratio"], 1)
        self.assertIsNone(groups["math", 3, 8]["summed_cpu_over_npu_warm_ratio"])
        for key in ("matched_requests", "identical_proposals", "usable_timing_pairs"):
            self.assertEqual(sum(g[key] for g in groups.values()), paired[key])
        self.assertAlmostEqual(paired["summed_cpu_over_npu_warm_ratio"], 101 / 26)

    def test_paired_summed_ratio_avoids_overflow(self):
        for a, b in zip(self.report["results"]["CPU"]["rows"],
                        self.report["results"]["NPU"]["rows"], strict=True):
            b.update(proposal=a["proposal"],
                     accepted_prefix_tokens=a["accepted_prefix_tokens"])
            for row in (a, b):
                row.update(median_seconds=1e308, sample_seconds=[1e308] * 3)
        paired = self.summary()["paired_devices"]
        self.assertEqual(paired["summed_cpu_over_npu_warm_ratio"], 1)
        self.assertTrue(all(g["summed_cpu_over_npu_warm_ratio"] == 1
                            for g in paired["groups"]))
        json.dumps(paired, allow_nan=False)

    def test_paired_summed_ratio_at_finite_float_boundary(self):
        for a, b in zip(self.report["results"]["CPU"]["rows"],
                        self.report["results"]["NPU"]["rows"], strict=True):
            b.update(proposal=a["proposal"],
                     accepted_prefix_tokens=a["accepted_prefix_tokens"])
            for row, seconds in ((a, sys.float_info.max), (b, 1.0)):
                row.update(median_seconds=seconds, sample_seconds=[seconds] * 3)
        paired = self.summary()["paired_devices"]
        self.assertEqual(paired["summed_cpu_over_npu_warm_ratio"], sys.float_info.max)
        self.assertTrue(all(g["summed_cpu_over_npu_warm_ratio"] == sys.float_info.max
                            for g in paired["groups"]))
        self.assertTrue(any(g["matched_requests"] == 1 for g in paired["groups"]))
        json.dumps(paired, allow_nan=False)

    def test_paired_devices_without_parity_or_second_device(self):
        pairs = self.summary()["paired_devices"]
        self.assertEqual(pairs["identical_proposals"], 0)
        self.assertEqual(pairs["usable_timing_pairs"], 0)
        self.assertIsNone(pairs["median_cpu_over_npu_warm_ratio"])
        del self.report["results"]["NPU"]
        self.report["config"]["devices"] = ["CPU"]
        self.assertIsNone(self.summary()["paired_devices"])

    def test_paired_devices_finite_ratios_and_stable_median(self):
        cpu = self.report["results"]["CPU"]["rows"]
        npu = self.report["results"]["NPU"]["rows"]
        for i, (a, b) in enumerate(zip(cpu, npu, strict=True)):
            b.update(proposal=a["proposal"],
                     accepted_prefix_tokens=a["accepted_prefix_tokens"])
            left, right = ((1e308, 1) if i < 2 else
                           (1e308, 1e-300) if i % 2 else (1e-300, 1e308))
            for row, seconds in ((a, left), (b, right)):
                row.update(median_seconds=seconds, sample_seconds=[seconds] * 3)
        # Also ensure the pre-existing grouped timing summaries serialize
        # without overflow when averaging two large finite row medians.
        summary = self.summary()
        json.dumps(summary, allow_nan=False)
        paired = summary["paired_devices"]
        self.assertEqual(paired["usable_timing_pairs"], 2)
        self.assertEqual(paired["median_cpu_over_npu_warm_ratio"], 1e308)
        self.assertEqual(paired["identical_proposals_without_ratio"], len(cpu) - 2)

    def test_reconstruct_depth_consistency_from_validated_rows(self):
        for result in self.report["results"].values():
            result["depth_consistency"] = {"status": "untrusted"}
            result["rows"].reverse()
        cpu = self.report["results"]["CPU"]["rows"]
        changed = next(row for row in cpu if
                       (row["case"], row["offset"], row["depth"]) == ("0", 0, 8))
        changed["proposal"] = [3, 7, 5]
        summary = self.summary()["depth_consistency"]
        self.assertEqual(summary["CPU"]["status"], "mismatch")
        self.assertEqual(summary["CPU"]["cross_depth_pairs"], 0)
        self.assertEqual(summary["CPU"]["equal_effective_depth_mismatches"], 1)
        pair = next(p for p in summary["CPU"]["pairs"] if not p["prefix_match"])
        self.assertEqual((pair["case"], pair["offset"], pair["first_mismatch_index"]),
                         ("0", 0, 1))
        self.assertEqual(summary["NPU"]["status"], "insufficient_cross_depth_coverage")
        self.assertEqual(summary["NPU"]["equal_effective_depth_mismatches"], 0)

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
