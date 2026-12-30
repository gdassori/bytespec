"""Synthetic offline controls; no hardware or model execution."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from benchmarks.tqwen import attribution, summary
from test_tqwen_profile import profile, comparison


class AttributionTests(unittest.TestCase):
    def test_exact_families(self):
        names = {
            "output_lo.weight": "output head",
            "output_hi.weight": "output head",
            "output_hc_mix.weight": "output hyperconnection",
            "hc_attn_mix.weight": "attention hyperconnection",
            "attn_qkv_gate.weight": "attention projections",
            "ssm_out.weight": "ssm projections",
            "ffn_up_shexp.weight": "shared expert",
            "ffn_gate_inp.weight": "router",
            "unrelated_attn.weight": "other matrix",
            "output_extra.weight": "other matrix",
        }
        for name, expected in names.items():
            with self.subTest(name=name):
                self.assertEqual(attribution.family("MUL_MAT", name), expected)
        self.assertEqual(attribution.family("MUL_MAT_ID", "output_hc_mix.weight"), "routed")
        self.assertEqual(attribution.family("GET_ROWS", "per_layer_token_embd.weight"),
                         "engram lookup")
        self.assertEqual(attribution.family("GET_ROWS", "other_per_layer_token_embd"),
                         "operator:GET_ROWS")

    def test_raw_keys_and_full_wall_accounting(self):
        raw = profile()
        # Replace the fixture's ten-nanosecond output projection with five
        # exact two-nanosecond components of the same format.
        names = ["output_lo.weight", "output_hi.weight", "output_hc_mix.weight",
                 "hc_attn_mix.weight", "attn_qkv_gate.weight"]
        for p in raw["passes"]:
            if p["trace"]:
                for token in p["tokens"]:
                    token["ops"][2:] = [["MUL_MAT", "u27_1", name, 2, 1, 0, 0]
                                        for name in names]
        result = attribution.analyze(raw)["modes"]["stock"]
        groups = {r["family"]: r for r in result["by_group"]}
        keys = {r["weight"]: r for r in result["by_raw_key"]}
        self.assertEqual(groups["output head"]["total_ns"], 80)
        self.assertEqual(groups["output hyperconnection"]["total_ns"], 40)
        self.assertEqual(groups["attention hyperconnection"]["total_ns"], 40)
        self.assertEqual(groups["attention projections"]["total_ns"], 40)
        self.assertEqual(keys["output_lo.weight"]["calls"], 20)
        self.assertEqual(sum(r["total_ns"] for r in result["by_group"]),
                         result["traced_total_ns"])
        self.assertEqual(result["traced_pass_ns"], [1100, 1100])
        self.assertAlmostEqual(sum(r["percent"] for r in result["by_group"]), 100)
        self.assertEqual(groups["dispatch and untraced decode"]["total_ns"], 400)
        self.assertEqual(groups["greedy selection"]["total_ns"], 200)
        # Raw keys include the format, not just the normalized name.
        routed = [r for r in result["by_raw_key"] if r["weight"] == "ffn_up_exps.weight"]
        self.assertEqual({r["format"] for r in routed}, {"p5_1", "t3_2"})

    def test_separate_abba_modes_and_existing_summary(self):
        raw = comparison()
        before = deepcopy(raw)
        result = attribution.analyze(raw)
        self.assertEqual(raw, before)
        self.assertEqual(result["comparison"]["speedup"], 2)
        for key, expected in (("stock", 200), ("cached", 100)):
            rows = result["modes"][key]["by_raw_key"]
            row = next(r for r in rows if r["weight"] == "output.weight")
            self.assertEqual(row["total_ns"], expected)
        self.assertEqual(result["comparison"]["cached_rows"], 75)
        self.assertEqual(result["comparison"]["total_rows"], 100)
        raw["passes"][7]["positions"] = 0
        with self.assertRaises(ValueError):
            attribution.analyze(raw)

    def test_report_provenance_and_reject_modified_summary(self):
        raw = profile()
        report = dict(schema_version=1, type="tqwen_cpu_profile", status="ok",
                      phase="complete", git_revision="a"*40, run_id="1", attempt="1",
                      raw=raw, summary=summary.summarize(raw))
        data = json.dumps(report).encode()
        result = attribution.analyze_report(data)
        self.assertEqual(result["profile_sha256"], sha256(data).hexdigest())
        self.assertEqual(result["recorded_identity"]["git_revision"], "a"*40)
        self.assertEqual(result["modes"]["stock"]["measured_tokens"], 20)
        report["summary"]["mean_plain_ms"] = 99
        with self.assertRaises(ValueError):
            attribution.analyze_report(json.dumps(report).encode())
        report["status"] = "deferred"
        with self.assertRaises(ValueError):
            attribution.analyze_report(json.dumps(report).encode())
        with self.assertRaises(ValueError):
            attribution.analyze_report(b'{"schema_version":1,"schema_version":1}')
