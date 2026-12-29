"""Regression tests for causal, modeled gross probe-spend accounting."""
import random
import unittest

from speculative.depth import Forecast, evaluate
from speculative.exploration import ExplorationController


def forecast(depth=0, cost=100):
    return Forecast((0.0,) * depth, 0, cost, 0, 0, 100, 100, 100)


class ProbeCreditTest(unittest.TestCase):
    def test_credit_accumulates_and_charges_only_completed_probes(self):
        controller = ExplorationController(interval=2, probe_budget_fraction=0.5)
        priors = [forecast(), forecast(2, 150)]
        for expected in (0.5, 1.0, 1.5):
            decision = controller.choose(priors, remaining_tokens=10)
            self.assertFalse(decision.exploratory)
            controller.observe(proposed=0, accepted=0)
            self.assertEqual(controller.probe_credit, expected)
        probe = controller.choose(priors, remaining_tokens=10)
        self.assertTrue(probe.exploratory)
        self.assertEqual(controller.probe_credit, 1.5)
        with self.assertRaises(ValueError):
            controller.observe(proposed=3, accepted=0)
        self.assertEqual(controller.probe_credit, 1.5)
        controller.abort()
        self.assertEqual(controller.choose(priors, remaining_tokens=10), probe)
        controller.observe(proposed=1, accepted=0)
        self.assertEqual(controller.probe_credit, 0)
        self.assertEqual(controller.exploratory_blocks, 1)

    def test_zero_disables_probes_and_credit_is_capped(self):
        priors = [forecast(), forecast(2, 150)]
        for fraction in (0, 1):
            controller = ExplorationController(interval=2, probe_budget_fraction=fraction)
            for _ in range(10):
                decision = controller.choose(priors, remaining_tokens=1)
                self.assertFalse(decision.exploratory)
                controller.observe(proposed=0, accepted=0)
            self.assertEqual(controller.probe_credit, 2 * fraction)
            for _ in range(8):
                decision = controller.choose(priors, remaining_tokens=10)
                controller.observe(proposed=decision.estimate.depth, accepted=0)
            if fraction == 0:
                self.assertEqual(controller.exploratory_blocks, 0)
            else:
                self.assertGreater(controller.exploratory_blocks, 0)

    def test_underflow_cannot_make_a_probe_free(self):
        controller = ExplorationController(interval=2, probe_budget_fraction=0)
        priors = [
            Forecast((), 0, 0, 0, 1e300, 1, 1, 1),
            Forecast((0.0,), 0, 0, 0, 1e-300, 1, 1, 1),
            Forecast((0.0, 0.0), 0, 0, 0, 1e-301, 1, 1, 1),
        ]
        for _ in range(4):
            decision = controller.choose(priors, remaining_tokens=10)
            self.assertFalse(decision.exploratory)
            controller.observe(proposed=decision.estimate.depth, accepted=0)
        self.assertEqual(controller.probe_credit, 0)

    def test_invalid_budget(self):
        for fraction in (-0.1, 1.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                ExplorationController(probe_budget_fraction=fraction)

    def test_randomized_gross_spend_bound_under_changing_costs(self):
        rng = random.Random(16035)
        fraction = 0.125
        controller = ExplorationController(interval=2, max_probe_cost_ratio=3,
                                           probe_budget_fraction=fraction)
        earned = spent = 0.0
        for _ in range(2000):
            priors = [forecast(0, rng.randrange(50, 151))]
            priors += [forecast(k, rng.randrange(50, 401)) for k in range(1, 5)]
            remaining = rng.randrange(1, 8)
            decision = controller.choose(priors, remaining_tokens=remaining)
            credit = controller.probe_credit
            if rng.randrange(10) == 0:
                controller.abort()
                self.assertEqual(controller.probe_credit, credit)
                continue
            if decision.exploratory:
                charge = decision.estimate.seconds / evaluate(priors[0]).seconds
                self.assertLessEqual(charge, credit)
                spent += charge
            else:
                earned += fraction
            controller.observe(proposed=decision.estimate.depth, accepted=0)
            self.assertGreaterEqual(controller.probe_credit, 0)
            self.assertLessEqual(controller.probe_credit, 3)
            self.assertLessEqual(spent + controller.probe_credit, earned + 1e-10)
        self.assertGreater(spent, 0)


if __name__ == "__main__":
    unittest.main()
