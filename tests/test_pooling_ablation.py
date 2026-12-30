"""Deterministic controls for the paired pooling experiment."""
import math
import unittest

from speculative.pooling_ablation import BUDGETS, SyntheticDrafter, compare_case


class PoolingAblationTests(unittest.TestCase):
    def compare(self, dependent=False, p=0.8, persistence=0.85):
        return compare_case(length=40, probability=p, persistence=persistence,
                            seeds=(2, 7, 11), depth_dependent=dependent)

    def test_proposal_law(self):
        for dependent in (False, True):
            drafter = SyntheticDrafter(dependent)
            self.assertEqual(drafter.propose((1,), 1, 4), (2,))
            self.assertEqual(drafter.propose((1, 3), 2, 3),
                             (3, 3) if dependent else (2, 2))

    def test_reproducibility_and_pairing(self):
        for dependent in (False, True):
            case = self.compare(dependent)
            self.assertEqual(case, self.compare(dependent))
            self.assertEqual(len(case["pooled_over_seeds"]), 9)
            for sample in case["samples"]:
                for row in sample["policies"].values():
                    self.assertEqual(row["emitted_tokens"], 40)
                    self.assertLessEqual(row["accepted_tokens"], 40)
                    self.assertGreater(row["modeled_seconds"], 0)
                    self.assertLessEqual(row["probes"],
                                         sum(row["requested_depth_counts"].values()))
            for label, row in case["pooled_over_seeds"].items():
                self.assertEqual(row["modeled_seconds"], math.fsum(
                    s["policies"][label]["modeled_seconds"] for s in case["samples"]))
            for comparison in case["comparisons"].values():
                self.assertEqual(comparison["pooled_wins"] +
                                 comparison["pooled_losses"] + comparison["ties"], 3)

    def test_negative_control_reverses_matches(self):
        shared = self.compare(False, p=1.0)
        dependent = self.compare(True, p=1.0)
        for a, b in zip(shared["samples"], dependent["samples"]):
            self.assertEqual(a["policies"]["fixed_0"], b["policies"]["fixed_0"])
            self.assertEqual(a["policies"]["fixed_1"], b["policies"]["fixed_1"])
            self.assertGreater(a["policies"]["fixed_2"]["accepted_tokens"],
                               b["policies"]["fixed_2"]["accepted_tokens"])
        self.assertIsNotNone(shared["hindsight_modeled_seconds"])
        self.assertIsNone(dependent["hindsight_modeled_seconds"])
        for row in dependent["pooled_over_seeds"].values():
            self.assertIsNone(row["relative_cost_over_hindsight"])

    def test_zero_budget_has_no_probes(self):
        for dependent in (False, True):
            case = self.compare(dependent)
            for label in ("isolated_0.0", "pooled_0.0"):
                self.assertEqual(case["pooled_over_seeds"][label]["probes"], 0)
            self.assertEqual(case["comparisons"]["0.0"]["ties"], 3)

    def test_paired_cost_change_and_shared_bound(self):
        case = self.compare()
        totals = case["pooled_over_seeds"]
        for budget in BUDGETS:
            label = "unlimited" if budget is None else str(budget)
            self.assertAlmostEqual(
                case["comparisons"][label]["relative_pooled_cost_change"],
                totals[f"pooled_{label}"]["modeled_seconds"] /
                totals[f"isolated_{label}"]["modeled_seconds"] - 1,
            )
        for row in totals.values():
            self.assertGreaterEqual(row["relative_cost_over_hindsight"], 0)

    def test_invalid_inputs(self):
        for seeds, dependent in (((), False), ((1, 1), False), ((1,), 1)):
            with self.assertRaises(ValueError):
                compare_case(length=10, probability=0.5, persistence=0,
                             seeds=seeds, depth_dependent=dependent)


if __name__ == "__main__":
    unittest.main()
