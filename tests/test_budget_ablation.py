"""Matched CPU controls for the optional modeled probe budget."""
import importlib.util
import unittest

from speculative.budget_ablation import BUDGET_SEEDS, TREATMENTS, budget_ablation
from speculative.compare_cpu_moe import EVALUATION_SEEDS, compare_case
from speculative.exploration_ablation import ADAPTIVE


class BudgetDesignTests(unittest.TestCase):
    def test_new_unique_seeds(self):
        self.assertEqual(len(set(BUDGET_SEEDS)), len(BUDGET_SEEDS))
        self.assertFalse(set(BUDGET_SEEDS) & set(EVALUATION_SEEDS))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class BudgetAblationTests(unittest.TestCase):
    def setUp(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_default_and_zero_budget_controls(self):
        seed = BUDGET_SEEDS[0]
        for correlated in (True, False):
            with self.subTest(correlated=correlated):
                default = compare_case(seed, correlated=correlated)
                unlimited = compare_case(seed, correlated=correlated,
                                         probe_budget_fraction=None)
                disabled = compare_case(seed, correlated=correlated, probe_interval=None)
                zero = compare_case(seed, correlated=correlated, probe_budget_fraction=0)
                self.assertEqual(default, unlimited)
                self.assertEqual(disabled, zero)
                self.assertEqual(default["results"][:5], zero["results"][:5])

    def test_zero_budget_suppresses_known_positive_probe_control(self):
        # The existing cadence ablation already establishes this positive control.
        default = compare_case(202603, correlated=True)
        zero = compare_case(202603, correlated=True, probe_budget_fraction=0)
        self.assertGreater(default["results"][-1]["probes"], 0)
        self.assertEqual(zero["results"][-1]["probes"], 0)
        self.assertEqual(default["results"][-1]["emitted"], zero["results"][-1]["emitted"])

    def test_invalid_budget(self):
        for value in (True, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compare_case(BUDGET_SEEDS[0], correlated=True,
                             probe_budget_fraction=value)

    def test_matched_totals_and_budget_wiring(self):
        seed = BUDGET_SEEDS[0]
        report = budget_ablation(4, 100, seeds=(seed,))
        treatments = report["treatments"]
        self.assertEqual([(t["probe_interval"], t["probe_budget_fraction"])
                          for t in treatments], list(TREATMENTS))
        self.assertEqual(treatments[0]["policies"], treatments[2]["policies"])
        self.assertEqual(treatments[0]["comparisons"], treatments[2]["comparisons"])
        for treatment in treatments:
            interval = treatment["probe_interval"]
            budget = treatment["probe_budget_fraction"]
            self.assertEqual(len(treatment["comparisons"]), 4)
            for correlated in (True, False):
                direct = compare_case(seed, correlated=correlated,
                                      draft_rate_scale=4, fixed_time_scale=100,
                                      probe_interval=interval,
                                      probe_budget_fraction=budget)
                for name in ADAPTIVE:
                    actual = next(r for r in direct["results"] if r["policy"] == name)
                    paired = next(r for r in treatment["comparisons"]
                                  if r["policy"] == name
                                  and r["correlated_drafter"] == correlated)
                    for key in ("probes", "proposed", "accepted", "modeled_seconds"):
                        self.assertEqual(paired[key], actual[key])
            for name in ADAPTIVE:
                rows = [r for r in treatment["comparisons"] if r["policy"] == name]
                self.assertEqual(treatment["adaptive_totals"][name]["probes"],
                                 sum(r["probes"] for r in rows))
                self.assertAlmostEqual(treatment["adaptive_totals"][name]["modeled_delta_seconds"],
                                       sum(r["modeled_delta_seconds"] for r in rows))


if __name__ == "__main__":
    unittest.main()
