import itertools
import unittest

from speculative.budget_regime_replay import (
    ConstantDrafter, FORECASTS, Phase, compare_scenario,
)
from speculative.clairvoyant_bound import compare_case, minimum_cost
from speculative.depth import evaluate
from speculative.replay import replay


class ClairvoyantBoundTests(unittest.TestCase):
    def test_exhaustive_small_traces_against_enumeration(self):
        costs = [evaluate(f).seconds for f in FORECASTS]

        def enumerate_costs(matches):
            if not matches:
                yield 0.0
                return
            for k in range(min(len(matches), len(costs))):
                accepted = next((i for i in range(k) if not matches[i]), k)
                for tail in enumerate_costs(matches[accepted + 1:]):
                    yield costs[k] + tail

        for n in range(1, 8):
            for matches in itertools.product((False, True), repeat=n):
                phases = tuple(Phase(1, match) for match in matches)
                bound = minimum_cost(phases)
                self.assertAlmostEqual(bound.modeled_seconds, min(enumerate_costs(matches)))
                self.assertEqual(len(bound.depths), len(bound.offsets))
                offset = 0
                for start, k in zip(bound.offsets, bound.depths, strict=True):
                    self.assertEqual(start, offset)
                    self.assertLess(k, n - offset)
                    accepted = next((i for i in range(k) if not matches[offset + i]), k)
                    offset += accepted + 1
                self.assertEqual(offset, n)

    def test_constant_traces_and_final_slot(self):
        poor = minimum_cost((Phase(9, False),))
        self.assertEqual(poor.depths, (0,) * 9)
        self.assertAlmostEqual(poor.modeled_seconds, 9.0)
        good = minimum_cost((Phase(9, True),))
        self.assertEqual(good.depths, (2, 2, 2))
        self.assertAlmostEqual(good.modeled_seconds, 3.9)
        self.assertEqual(minimum_cost((Phase(1, True),)).depths, (0,))

    def test_bound_and_comparator_share_costs(self):
        phases = (Phase(7, False), Phase(9, True), Phase(3, False))
        bound = minimum_cost(phases)
        for label, row in compare_scenario(phases).items():
            with self.subTest(label=label):
                self.assertGreaterEqual(row["summary"]["modeled_seconds"] + 1e-10,
                                        bound.modeled_seconds)
        truth = tuple(2 if p.favorable else 3 for p in phases for _ in range(p.length))
        baseline = replay((1,), truth, depth=0, vocab_size=5, eos=4,
                          context_limit=len(truth) + 1, max_new_tokens=len(truth),
                          drafter=ConstantDrafter(), forecasts=FORECASTS)
        self.assertEqual(baseline.emitted, truth)
        self.assertAlmostEqual(baseline.summary()["modeled_seconds"], len(truth))

    def test_paired_report(self):
        report = compare_case(length=40, probability=0.5, persistence=0.85, seeds=(2, 5))
        self.assertEqual(report, compare_case(length=40, probability=0.5,
                                              persistence=0.85, seeds=(2, 5)))
        self.assertEqual(len(report["policies"]), 9)
        self.assertEqual(report["policies"]["fixed_0"]["modeled_speedup_vs_k0"], 1.0)
        for row in report["policies"].values():
            self.assertGreaterEqual(row["relative_cost_over_hindsight"], 0)
            self.assertAlmostEqual(
                row["modeled_speedup_vs_k0"] * (1 + row["relative_cost_over_hindsight"]),
                report["hindsight_speedup_vs_k0"],
            )

    def test_invalid_phases_and_seeds(self):
        for phases in ((), (Phase(0, True),), (Phase(True, False),), (Phase(1, 1),)):
            with self.subTest(phases=phases), self.assertRaises(ValueError):
                minimum_cost(phases)
        for seeds in ((), (1, 1)):
            with self.assertRaises(ValueError):
                compare_case(length=4, probability=0.5, persistence=0.5, seeds=seeds)


if __name__ == "__main__":
    unittest.main()
