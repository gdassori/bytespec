"""Matched-report regressions using real CPU replay over synthetic traces."""
import hashlib
import json
import random
import unittest
from unittest.mock import patch

from speculative.depth import Forecast
from speculative.exploration import ExplorationController
from speculative.replay_report import compare_prompt_lookup


PRIORS = [Forecast((0.99,) * k, 0, 100 + 15 * k, 0, 0, 100, 100, 100)
          for k in range(3)]


def case(name, workload, prompt, truth, limit):
    return dict(id=name, workload=workload, prompt=prompt, continuation=truth,
                max_new_tokens=limit)


def encode(cases):
    return json.dumps(dict(version=1, provenance="synthetic", target_revision="fixture-v1",
                           tokenizer_sha256="a" * 64, runtime="fixture v1", vocab_size=10,
                           context_limit=64, eos=9, cases=cases)).encode()


class ReplayReportTest(unittest.TestCase):
    def test_matched_totals_and_weighted_rates(self):
        raw = encode([case("a", "code", [1, 2, 1], [2, 1, 2, 9], 10),
                      case("b", "code", [1], [9], 10),
                      case("c", "math", [1], [8, 7, 9], 10),
                      case("d", "prose", [1], [], 0)])
        report = compare_prompt_lookup(raw, PRIORS, fixed_depths=[2, 1], interval=None)
        self.assertEqual(report["manifest_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["provenance"], "synthetic")
        self.assertEqual(report["fixed_depths"], [1, 2])
        self.assertEqual(len(report["cases"]), 16)
        self.assertEqual(report["overall"]["baseline"]["modeled_logical_bytes"], 800)
        self.assertEqual(report["overall"]["baseline"]["requested_depth_counts"],
                         [{"depth": 0, "blocks": 8}])
        for name, summary in report["overall"].items():
            rows = [r for r in report["cases"] if r["policy"] == name]
            self.assertEqual(summary["emitted_tokens"], 8)
            self.assertEqual(summary["verification_blocks"], sum(r["verification_blocks"] for r in rows))
            self.assertAlmostEqual(summary["modeled_seconds_per_token"],
                                   sum(r["modeled_seconds"] for r in rows) / 8)
            self.assertEqual(summary["modeled_logical_bytes_per_token"],
                             sum(r["modeled_logical_bytes"] for r in rows) / 8)
            self.assertEqual(report["by_workload"]["code"][name]["emitted_tokens"], 5)
            self.assertEqual(report["by_workload"]["math"][name]["emitted_tokens"], 3)
            empty = report["by_workload"]["prose"][name]
            self.assertIsNone(empty["modeled_seconds_per_token"])
            self.assertIsNone(empty["acceptance_fraction"])
            self.assertEqual(empty["conditional_positions"], [])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_isolation_and_order_independence(self):
        cases = [case("bad", "code", [1, 2, 1], [8] * 6 + [9], 12),
                 case("good", "code", [1, 2, 1], [2, 1] * 4 + [9], 12)]
        def run(items):
            return compare_prompt_lookup(encode(items), PRIORS, fixed_depths=[2],
                                         interval=2, max_zero_accepts=1, window=2)
        with patch("speculative.replay_report.ExplorationController", wraps=ExplorationController) as factory:
            first = run(cases)
            self.assertEqual(factory.call_count, 2)
        second = run(cases[::-1])
        self.assertEqual(first["overall"], second["overall"])
        self.assertEqual(first["by_workload"], second["by_workload"])
        def rows(report):
            return {(r["case_id"], r["policy"]): r for r in report["cases"]}
        self.assertEqual(rows(first), rows(second))
        self.assertEqual(rows(first)[("good", "adaptive")], rows(run(cases[1:]))[("good", "adaptive")])

    def test_invalid_configuration_even_with_empty_trace(self):
        raw = encode([case("empty", "code", [1], [], 0)])
        for depths in ([], [0], [True], [2, 2], [3]):
            with self.subTest(depths=depths), self.assertRaises(ValueError):
                compare_prompt_lookup(raw, PRIORS, fixed_depths=depths)
        with self.assertRaises(ValueError):
            compare_prompt_lookup(raw, PRIORS[::2], fixed_depths=[2])
        with self.assertRaises(ValueError):
            compare_prompt_lookup(raw, PRIORS, fixed_depths=[2], interval=1)
        with self.assertRaises(ValueError):
            compare_prompt_lookup(raw, PRIORS, fixed_depths=[2], max_ngram=0)

    def test_randomized_aggregation(self):
        rng = random.Random(16115)
        cases = []
        for i in range(200):
            prompt = [rng.randrange(9) for _ in range(rng.randrange(1, 16))]
            truth = [rng.randrange(9) for _ in range(rng.randrange(20))] + [9]
            cases.append(case(str(i), ("code", "math", "prose")[i % 3], prompt,
                              truth, len(truth) + rng.randrange(5)))
        report = compare_prompt_lookup(encode(cases), PRIORS, fixed_depths=[1, 2])
        for policy, totals in report["overall"].items():
            rows = [r for r in report["cases"] if r["policy"] == policy]
            self.assertEqual(totals["cases"], 200)
            self.assertEqual(totals["emitted_tokens"], sum(len(c["continuation"]) for c in cases))
            self.assertEqual(totals["accepted_tokens"] + totals["discarded_proposals"],
                             totals["proposed_tokens"])
            self.assertEqual(totals["verification_blocks"],
                             sum(d["blocks"] for d in totals["requested_depth_counts"]))
            self.assertEqual(totals["modeled_logical_bytes"],
                             sum((100 + 15 * d["depth"]) * d["blocks"]
                                 for d in totals["requested_depth_counts"]))
            self.assertEqual(totals["accepted_tokens"],
                             sum(p["accepted"] for p in totals["conditional_positions"]))
            for p in totals["conditional_positions"]:
                matching = [x for r in rows for x in r["conditional_positions"]
                            if x["position"] == p["position"]]
                self.assertEqual(p["reached"], sum(x["reached"] for x in matching))
                self.assertEqual(p["accepted"], sum(x["accepted"] for x in matching))
            self.assertEqual(totals["modeled_logical_bytes"], sum(
                group[policy]["modeled_logical_bytes"] for group in report["by_workload"].values()))


if __name__ == "__main__":
    unittest.main()
