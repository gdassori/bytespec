"""Synthetic timing fixtures for the conditional MTP verifier budget."""
from copy import deepcopy
import unittest

from benchmarks.native_runtime.intel_mtp_budget import summarize_budget, trial_budget


def trial():
    blocks = [dict(cursor=i, proposals=[1, 2], committed=3,
                   draft_wall_ns=10, prime_wall_ns=5, gather_ns=2)
              for i in range(0, 63, 3)]
    elapsed = 2200
    return dict(blocks=blocks, step_ns=[100]*21+[50], queue_ns=[80]*21+[40],
                elapsed_ns=elapsed, tokens=list(range(64)), tok_s=64e9/elapsed)


class BudgetTests(unittest.TestCase):
    def test_partition(self):
        sample = trial_budget(trial())
        self.assertEqual(sample["verify_ns"], 1680)
        self.assertEqual(sample["tail_ns"], 50)
        self.assertEqual(sample["unattributed_ns"], 113)
        self.assertEqual(sum(v for k, v in sample.items() if k.endswith("_ns") and k != "elapsed_ns"), 2200)

    def test_goal_solver(self):
        data = [trial() for _ in range(8)]
        goal = 64e9/1360
        result = summarize_budget(data, goal)
        self.assertAlmostEqual(result["verifier_scale"], .5)
        self.assertAlmostEqual(result["required_verifier_reduction"], .5)
        self.assertIsNone(summarize_budget(data, 64e9/500)["verifier_scale"])
        self.assertEqual(summarize_budget(data, 1)["verifier_scale"], 1)

    def test_heterogeneous_median(self):
        data = [trial() for _ in range(8)]
        for i, t in enumerate(data):
            t["elapsed_ns"] += i*30
            t["tok_s"] = 64e9/t["elapsed_ns"]
        from statistics import median
        goal = median(64e9/(t["elapsed_ns"]-420) for t in data)
        self.assertAlmostEqual(summarize_budget(data, goal)["verifier_scale"], .75)

    def test_reject_invalid(self):
        for changes in (dict(queue_ns=[101]*22), dict(step_ns=[101]*22),
                        dict(tok_s=1), dict(tokens=[]), dict(queue_ns=[80]*21)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                trial_budget(dict(trial(), **changes))
        t = deepcopy(trial())
        t["blocks"][0]["draft_wall_ns"] = 90
        with self.assertRaises(ValueError):
            trial_budget(t)
        with self.assertRaises(ValueError):
            summarize_budget([trial()]*7, 40)
        with self.assertRaises(ValueError):
            summarize_budget([trial()]*8, float("nan"))
