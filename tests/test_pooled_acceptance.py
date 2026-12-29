"""Synthetic controls for opt-in cross-depth conditional acceptance pooling."""
import random
import unittest

from speculative.calibration import AcceptanceCalibration
from speculative.depth import Forecast
from speculative.exploration import ExplorationController


def forecast(depth, p=0.1, cost=100):
    return Forecast((p,) * depth, 0, cost, 0, 0, 100, 100, 100)


class PooledAcceptanceTests(unittest.TestCase):
    def test_censoring_and_short_proposals(self):
        c = AcceptanceCalibration(prior_strength=2, pool_depths=True)
        c.observe(4, 4, 1)
        c.observe(2, 1, 1)
        c.observe(3, 3, 3)
        c.observe(0, 0, 0)
        self.assertEqual(c.counts(4), ((3, 3), (2, 1), (1, 1), (0, 0)))
        self.assertEqual(c.counts(2), ((3, 3), (2, 1)))
        self.assertEqual(c.counts(0), ())
        self.assertEqual(c.calibrate(forecast(4, 0.5)).acceptance,
                         (0.8, 0.5, 2 / 3, 0.5))

    def test_global_window_against_independent_oracle(self):
        rng = random.Random(16040)
        for window in (None, 1, 7):
            c = AcceptanceCalibration(pool_depths=True, window=window)
            history = []
            for _ in range(500):
                k = rng.randrange(7)
                n = rng.randrange(k + 1)
                a = rng.randrange(n + 1)
                c.observe(k, n, a)
                if n:
                    history.append((n, a))
                retained = history if window is None else history[-window:]
                for depth in range(7):
                    expected = tuple(
                        (sum(n > i and a >= i for n, a in retained),
                         sum(a > i for _, a in retained))
                        for i in range(depth)
                    )
                    self.assertEqual(c.counts(depth), expected)

    def test_pooling_transfers_evidence_but_default_does_not(self):
        priors = [forecast(0), forecast(1, cost=110), forecast(2, cost=130)]
        for pooled in (False, True):
            c = ExplorationController(prior_strength=1, interval=2,
                                      pool_acceptance_depths=pooled)
            first = c.choose(priors, remaining_tokens=10)
            self.assertEqual(first.estimate.depth, 0)
            c.observe(proposed=0, accepted=0)
            probe = c.choose(priors, remaining_tokens=10)
            self.assertEqual(probe.estimate.depth, 1)
            c.observe(proposed=1, accepted=1)
            self.assertEqual(c.counts(2), ((1, 1), (0, 0)) if pooled
                             else ((0, 0), (0, 0)))
            decision = c.choose(priors, remaining_tokens=10)
            self.assertEqual(decision.estimate.depth, 1)
            c.abort()
            self.assertEqual(c.completed_blocks, 2)
            self.assertEqual(c.counts(1), ((1, 1),))

    def test_pooling_can_change_choice_without_fabricating_tail_evidence(self):
        priors = [forecast(0), forecast(1, cost=190), forecast(2, cost=120)]
        for pooled in (False, True):
            c = ExplorationController(prior_strength=1, interval=2,
                                      pool_acceptance_depths=pooled)
            c.choose(priors, remaining_tokens=10)
            c.observe(proposed=0, accepted=0)
            self.assertEqual(c.choose(priors, remaining_tokens=10).estimate.depth, 1)
            c.observe(proposed=1, accepted=1)
            decision = c.choose(priors, remaining_tokens=10)
            self.assertEqual(decision.estimate.depth, 2 if pooled else 0)
            self.assertFalse(decision.exploratory)
            self.assertEqual(c.counts(2)[1], (0, 0))
            c.abort()

    def test_invalid_inputs_do_not_mutate_counts(self):
        for value in (0, 1, None, "true"):
            with self.assertRaises(ValueError):
                AcceptanceCalibration(pool_depths=value)
            with self.assertRaises(ValueError):
                ExplorationController(pool_acceptance_depths=value)
        c = AcceptanceCalibration(pool_depths=True, window=1)
        c.observe(2, 2, 1)
        before = c.counts(3)
        for args in ((1, 2, 1), (2, 1, 2), (0, 0, 1), (True, 1, 0)):
            with self.assertRaises(ValueError):
                c.observe(*args)
        self.assertEqual(c.counts(3), before)


if __name__ == "__main__":
    unittest.main()
