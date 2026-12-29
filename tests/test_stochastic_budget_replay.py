import math
import unittest

from speculative.budget_regime_replay import Phase
from speculative.stochastic_budget_replay import compare_samples, sample_phases


class StochasticBudgetReplayTests(unittest.TestCase):
    def test_stationary_boundary_cases(self):
        for persistence in (0.0, 0.85, 1.0):
            self.assertEqual(sample_phases(17, 0, persistence, 3), (Phase(17, False),))
            self.assertEqual(sample_phases(17, 1, persistence, 3), (Phase(17, True),))
        frozen = sample_phases(17, 0.5, 1.0, 3)
        self.assertEqual(len(frozen), 1)
        self.assertEqual(frozen[0].length, 17)

    def test_seeded_run_length_encoding(self):
        phases = sample_phases(240, 0.5, 0.85, 4)
        self.assertEqual(phases, sample_phases(240, 0.5, 0.85, 4))
        self.assertEqual(sum(p.length for p in phases), 240)
        self.assertTrue(all(p.length > 0 for p in phases))
        self.assertTrue(all(a.favorable != b.favorable for a, b in zip(phases, phases[1:])))
        self.assertNotEqual(phases, sample_phases(240, 0.5, 0.85, 5))

    def test_persistence_changes_transition_rate_on_frozen_seeds(self):
        def transitions(persistence):
            return sum(len(sample_phases(240, 0.5, persistence, s)) - 1 for s in range(8))
        self.assertLess(transitions(0.85), transitions(0.0))

    def test_paired_costs_and_exact_emission(self):
        report = compare_samples(length=64, probability=0.5, persistence=0.85, seeds=(2, 5))
        self.assertEqual(report, compare_samples(length=64, probability=0.5, persistence=0.85,
                                                seeds=(2, 5)))
        self.assertEqual(len(report["pooled"]), 9)
        baseline = report["pooled"]["fixed_0"]["modeled_seconds"]
        self.assertEqual(report["pooled"]["fixed_0"]["modeled_speedup_vs_k0"], 1.0)
        for label, pooled in report["pooled"].items():
            runs = [s["policies"][label] for s in report["samples"]]
            self.assertEqual(pooled["emitted_tokens"], 128)
            self.assertTrue(all(r["emitted_tokens"] == 64 for r in runs))
            self.assertEqual(pooled["modeled_seconds"], math.fsum(r["modeled_seconds"] for r in runs))
            self.assertAlmostEqual(pooled["modeled_speedup_vs_k0"], baseline / pooled["modeled_seconds"])
            self.assertEqual(pooled["probes"], sum(r["probes"] for r in runs))
        self.assertEqual(report["pooled"]["adaptive_0.0"]["probes"], 0)

    def test_invalid_inputs(self):
        for args in ((0, 0.5, 0.5, 0), (3, -0.1, 0.5, 0), (3, 0.5, float("nan"), 0),
                     (3, 0.5, 1.1, 0), (3, 0.5, 0.5, True)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                sample_phases(*args)
        for seeds in ((), (3, 3)):
            with self.assertRaises(ValueError):
                compare_samples(length=8, probability=0.5, persistence=0.5, seeds=seeds)


if __name__ == "__main__":
    unittest.main()
