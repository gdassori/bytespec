"""Synthetic tests for the optional zero-acceptance guard."""
import unittest
from dataclasses import replace

from speculative.depth import Forecast
from speculative.exploration import ExplorationController


def forecast(depth=0, cost=100):
    return Forecast((0.99,) * depth, 0, cost, 0, 0, 100, 100, 100)


class ZeroGuardTest(unittest.TestCase):
    def test_strong_prior_cannot_prevent_fallback(self):
        priors = [forecast(), forecast(2, 130)]
        guarded = ExplorationController(window=1, prior_strength=1000000,
                                        interval=None, max_zero_accepts=3)
        default = ExplorationController(window=1, prior_strength=1000000,
                                        interval=None)
        for _ in range(3):
            for controller in (guarded, default):
                self.assertEqual(controller.choose(priors, remaining_tokens=10).estimate.depth, 2)
                controller.observe(proposed=2, accepted=0)
        self.assertEqual(guarded.choose(priors, remaining_tokens=10).estimate.depth, 0)
        self.assertEqual(default.choose(priors, remaining_tokens=10).estimate.depth, 2)

    def test_probe_recovery_and_failed_probe(self):
        c = ExplorationController(interval=2, max_zero_accepts=1,
                                  prior_strength=1000000, window=1)
        priors = [forecast(), forecast(2, 130)]
        self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 2)
        c.observe(proposed=2, accepted=0)
        for accepted in (0, 1):
            probe = c.choose(priors, remaining_tokens=10)
            self.assertTrue(probe.exploratory)
            self.assertEqual((probe.preferred_depth, probe.estimate.depth), (0, 2))
            c.observe(proposed=2, accepted=accepted)
            normal = c.choose(priors, remaining_tokens=10)
            self.assertFalse(normal.exploratory)
            self.assertEqual(normal.estimate.depth, 2 if accepted else 0)
            c.observe(proposed=normal.estimate.depth, accepted=normal.estimate.depth)

    def test_depth_isolation_and_empty_abort_atomicity(self):
        c = ExplorationController(interval=None, max_zero_accepts=2,
                                  prior_strength=1000000)
        priors = [forecast(), forecast(1, 120), forecast(2, 130)]
        for proposed in (2, 0, 2):
            self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 2)
            with self.assertRaises(ValueError):
                c.observe(proposed=3, accepted=0)
            c.abort()
            self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 2)
            c.observe(proposed=proposed, accepted=0)
        self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 1)
        c.observe(proposed=1, accepted=0)
        self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 1)
        c.observe(proposed=1, accepted=0)
        self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 0)

    def test_validation_and_probe_constraints(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                ExplorationController(max_zero_accepts=value)
        c = ExplorationController(interval=2, max_probe_cost_ratio=1.2,
                                  max_zero_accepts=1)
        priors = [forecast(), forecast(2, 130)]
        c.choose(priors, remaining_tokens=10)
        c.observe(proposed=2, accepted=0)
        with self.assertRaises(ValueError):
            c.choose([priors[0], replace(priors[1], expert_bytes=-1)], remaining_tokens=10)
        self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 0)
        c.observe(proposed=0, accepted=0)
        self.assertEqual(c.choose(priors, remaining_tokens=2).estimate.depth, 0)


if __name__ == "__main__":
    unittest.main()
