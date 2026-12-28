import random
import unittest
from dataclasses import replace

from speculative.depth import Forecast, choose_depth, evaluate


def forecast(p=(), *, draft=0, expert=100, other=0, fixed=0, rate=100):
    return Forecast(tuple(p), draft, expert, other, fixed, 100, rate, 100)


class DepthTest(unittest.TestCase):
    def test_conditional_survival_and_stage_costs(self):
        e = evaluate(forecast((0.5, 0.8), draft=10, expert=60, other=20,
                              fixed=0.1, rate=50))
        self.assertAlmostEqual(e.emitted, 1.9)
        self.assertAlmostEqual(e.seconds, 1.6)
        self.assertAlmostEqual(e.bytes_per_token, 90 / 1.9)

    def test_fewer_bytes_can_be_slower(self):
        base = forecast()
        fast = forecast((1, 1), expert=120, draft=10)
        slow = replace(fast, expert_bytes_per_second=30)
        self.assertEqual(choose_depth([base, fast], remaining_tokens=10).depth, 2)
        self.assertLess(evaluate(slow).bytes_per_token, evaluate(base).bytes_per_token)
        self.assertEqual(choose_depth([base, slow], remaining_tokens=10).depth, 0)

    def test_rejected_tail_cost_and_margin(self):
        base = forecast()
        rejected = forecast((0, 1), draft=10, expert=100)
        small_gain = forecast((1,), expert=195)
        self.assertEqual(choose_depth([base, rejected, small_gain], remaining_tokens=4).depth, 0)
        self.assertEqual(choose_depth([base, small_gain], remaining_tokens=4,
                                      min_speedup=1).depth, 1)

    def test_budget_and_tie(self):
        base = forecast()
        one = forecast((1,))
        two = forecast((1, 1), expert=150)
        self.assertEqual(choose_depth([two, one, base], remaining_tokens=4).depth, 1)
        self.assertEqual(choose_depth([two, one, base], remaining_tokens=1).depth, 0)
        self.assertEqual(choose_depth([two, base], remaining_tokens=2).depth, 0)

    def test_invalid_inputs(self):
        base = forecast()
        for f in (forecast((float('nan'),)), forecast((1.1,)), forecast((-0.1,)),
                  forecast(rate=0), forecast(rate=float('inf')), forecast(expert=True),
                  forecast(expert=0), forecast(draft=1), forecast(fixed=-1)):
            with self.subTest(f=f), self.assertRaises(ValueError):
                evaluate(f)
        for choices in ([], [forecast((1,))], [base, base]):
            with self.assertRaises(ValueError):
                choose_depth(choices, remaining_tokens=4)
        for budget in (0, True, 1.5):
            with self.assertRaises(ValueError):
                choose_depth([base], remaining_tokens=budget)
        with self.assertRaises(ValueError):
            choose_depth([base], remaining_tokens=2, min_speedup=0.9)

    def test_randomized_expected_emission(self):
        rng = random.Random(160)
        for _ in range(500):
            p = tuple(rng.random() for _ in range(rng.randrange(9)))
            survival = 1.0
            expectation = 0.0
            for i, a in enumerate(p):
                expectation += (i + 1) * survival * (1 - a)
                survival *= a
            expectation += (len(p) + 1) * survival
            self.assertAlmostEqual(evaluate(forecast(p)).emitted, expectation)


if __name__ == '__main__':
    unittest.main()
