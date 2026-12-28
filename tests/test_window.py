"""Sliding acceptance window tests using only synthetic block outcomes."""
import random
import unittest

from speculative.calibration import AcceptanceCalibration
from speculative.depth import Forecast
from speculative.exploration import ExplorationController


def forecast(depth=0, p=0.9, cost=100):
    return Forecast((p,) * depth, 0, cost, 0, 0, 100, 100, 100)


class WindowTest(unittest.TestCase):
    def test_eviction_censoring_and_depth_isolation(self):
        c = AcceptanceCalibration(prior_strength=2, window=2)
        c.observe(3, 3, 3)
        c.observe(3, 3, 1)
        c.observe(2, 2, 0)
        c.observe(3, 0, 0)
        c.observe(0, 0, 0)
        self.assertEqual(c.counts(3), ((2, 2), (2, 1), (1, 1)))
        c.observe(3, 1, 0)
        self.assertEqual(c.counts(3), ((2, 1), (1, 0), (0, 0)))
        self.assertEqual(c.counts(2), ((1, 0), (0, 0)))
        self.assertEqual(c.calibrate(forecast(3, 0.5)).acceptance,
                         (0.5, 1 / 3, 0.5))

    def test_window_one_and_invalid_observations(self):
        c = AcceptanceCalibration(window=1)
        c.observe(2, 2, 2)
        with self.assertRaises(ValueError):
            c.observe(2, 3, 0)
        self.assertEqual(c.counts(2), ((1, 1), (1, 1)))
        c.observe(2, 2, 0)
        self.assertEqual(c.counts(2), ((1, 0), (0, 0)))
        for window in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                AcceptanceCalibration(window=window)
            with self.assertRaises(ValueError):
                ExplorationController(window=window)

    def test_randomized_recent_history_oracle(self):
        rng = random.Random(16011)
        for window in (1, 3, 16, None):
            c = AcceptanceCalibration(window=window)
            history = []
            for _ in range(500):
                k = rng.randrange(7)
                n = rng.randrange(k + 1)
                a = rng.randrange(n + 1)
                c.observe(k, n, a)
                history.append((k, n, a))
                for d in range(7):
                    recent = [(n, a) for k, n, a in history if k == d and n]
                    if window is not None:
                        recent = recent[-window:]
                    expected = tuple((sum(n > i and a >= i for n, a in recent),
                                      sum(a > i for n, a in recent)) for i in range(d))
                    self.assertEqual(c.counts(d), expected)

    def test_controller_reacts_to_acceptance_drop(self):
        priors = [forecast(), forecast(2, cost=130)]
        controllers = [ExplorationController(prior_strength=2, interval=None, window=w)
                       for w in (8, None)]
        fallback = []
        for c in controllers:
            for _ in range(100):
                self.assertEqual(c.choose(priors, remaining_tokens=100).estimate.depth, 2)
                c.observe(proposed=2, accepted=2)
            for rejected in range(1001):
                d = c.choose(priors, remaining_tokens=100)
                if d.estimate.depth == 0:
                    c.observe(proposed=0, accepted=0)
                    fallback.append(rejected)
                    break
                c.observe(proposed=2, accepted=0)
            else:
                self.fail("Controller never fell back")
        self.assertLessEqual(fallback[0], 8)
        self.assertGreater(fallback[1], 100)

    def test_abort_does_not_evict(self):
        c = ExplorationController(window=1, interval=None)
        priors = [forecast(), forecast(2, cost=130)]
        c.choose(priors, remaining_tokens=10)
        c.observe(proposed=2, accepted=2)
        c.choose(priors, remaining_tokens=10)
        c.abort()
        self.assertEqual(c.counts(2), ((1, 1), (1, 1)))
        c.choose(priors, remaining_tokens=10)
        c.observe(proposed=0, accepted=0)
        self.assertEqual(c.counts(2), ((1, 1), (1, 1)))


if __name__ == "__main__":
    unittest.main()
