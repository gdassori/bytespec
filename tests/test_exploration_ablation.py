"""Paired exploration controls; no target-hardware performance claims."""
import importlib.util
import unittest

from speculative.compare_cpu_moe import compare_case
from speculative.exploration_ablation import ADAPTIVE, INTERVALS, ablation


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class ExplorationAblationTests(unittest.TestCase):
    def setUp(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_default_unchanged_and_disabled_probes(self):
        original = compare_case(202603, correlated=True)
        self.assertEqual(original, compare_case(202603, correlated=True, probe_interval=4))
        disabled = compare_case(202603, correlated=True, probe_interval=None)
        self.assertEqual(original["results"][:5], disabled["results"][:5])
        self.assertTrue(all(row["probes"] == 0 for row in disabled["results"]))
        self.assertTrue(all(row["emitted"] == original["results"][0]["emitted"]
                            for row in disabled["results"]))
        self.assertGreater(original["results"][-1]["probes"], 0)

    def test_invalid_interval(self):
        for value in (True, 0, 1, -3, 4.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_case(202603, correlated=True, probe_interval=value)

    def test_paired_aggregation_matches_independent_runs(self):
        report = ablation(4, 100, seeds=(202603,))
        self.assertEqual([row["probe_interval"] for row in report["treatments"]], list(INTERVALS))
        baseline = {correlated: compare_case(202603, correlated=correlated,
                                            draft_rate_scale=4, fixed_time_scale=100,
                                            probe_interval=None)
                    for correlated in (True, False)}
        for treatment in report["treatments"]:
            self.assertEqual(len(treatment["comparisons"]), 4)
            for name in ADAPTIVE:
                rows = [r for r in treatment["comparisons"] if r["policy"] == name]
                self.assertEqual(len(rows), 2)
                for row in rows:
                    control = next(r for r in baseline[row["correlated_drafter"]]["results"]
                                   if r["policy"] == name)
                    self.assertEqual(row["no_probe_modeled_seconds"], control["modeled_seconds"])
                    self.assertEqual(row["modeled_delta_seconds"],
                                     row["modeled_seconds"] - control["modeled_seconds"])
                    if treatment["probe_interval"] is None:
                        self.assertEqual(row["probes"], 0)
                        self.assertEqual(row["modeled_delta_seconds"], 0)
                total = treatment["adaptive_totals"][name]
                self.assertEqual(total["probes"], sum(r["probes"] for r in rows))
                self.assertAlmostEqual(total["modeled_delta_seconds"],
                                       sum(r["modeled_delta_seconds"] for r in rows))
                self.assertAlmostEqual(treatment["policies"][name]["modeled_seconds"],
                                       sum(r["modeled_seconds"] for r in rows))


if __name__ == "__main__":
    unittest.main()
