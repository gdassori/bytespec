"""Offline calibration tests; all observations and costs are synthetic."""
import random
import unittest
from dataclasses import replace

from speculative.calibration import AcceptanceCalibration
from speculative.depth import Forecast


def forecast(p=(), *, draft=0, expert=100):
    return Forecast(tuple(p), draft, expert, 0, 0, 100, 100, 100)


class CalibrationTest(unittest.TestCase):
    def test_censoring_and_depth_isolation(self):
        c = AcceptanceCalibration(prior_strength=2)
        c.observe(4, 4, 1)
        c.observe(4, 2, 2)
        c.observe(4, 0, 0)
        c.observe(2, 2, 0)
        self.assertEqual(c.counts(4), ((2, 2), (2, 1), (0, 0), (0, 0)))
        self.assertEqual(c.counts(2), ((1, 0), (0, 0)))
        self.assertEqual(c.calibrate(forecast((0.5,) * 4)).acceptance,
                         (0.75, 0.5, 0.5, 0.5))

    def test_prior_and_costs_unchanged(self):
        c = AcceptanceCalibration()
        prior = forecast((0.1, 0.9), draft=10, expert=125)
        self.assertEqual(c.calibrate(prior), prior)
        self.assertEqual(AcceptanceCalibration(prior_strength=3).calibrate(prior), prior)
        c.observe(0, 0, 0)
        self.assertEqual(c.counts(0), ())
        c.observe(2, 2, 2)
        calibrated = c.calibrate(prior)
        self.assertEqual(replace(calibrated, acceptance=prior.acceptance), prior)
        self.assertGreater(calibrated.acceptance[0], prior.acceptance[0])
        self.assertEqual(prior.acceptance, (0.1, 0.9))

    def test_repeated_rejections_trigger_fallback(self):
        c = AcceptanceCalibration(prior_strength=2)
        candidates = [forecast(), forecast((0.95, 0.95), draft=20, expert=110)]
        self.assertEqual(c.choose(candidates, remaining_tokens=16).depth, 2)
        for _ in range(30):
            c.observe(2, 2, 0)
        before = c.counts(2)
        self.assertEqual(c.choose(candidates, remaining_tokens=16).depth, 0)
        self.assertEqual(c.counts(2), before)
        self.assertEqual(c.choose(candidates, remaining_tokens=1).depth, 0)

    def test_invalid_is_atomic(self):
        c = AcceptanceCalibration()
        c.observe(2, 2, 1)
        before = c.counts(2)
        for args in ((2, 3, 0), (2, 1, 2), (2, 1, -1), (-1, 0, 0), (2, True, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                c.observe(*args)
        self.assertEqual(c.counts(2), before)
        for p in (float("nan"), float("inf"), -0.01, 1.01):
            with self.assertRaises(ValueError):
                c.calibrate(forecast((p,)))
        for strength in (0, True, 1.5, 1_000_001):
            with self.assertRaises(ValueError):
                AcceptanceCalibration(prior_strength=strength)

    def test_randomized_counts_against_independent_oracle(self):
        rng = random.Random(160)
        c = AcceptanceCalibration(prior_strength=3)
        history = []
        for _ in range(500):
            k = rng.randrange(9)
            n = rng.randrange(k + 1)
            a = rng.randrange(n + 1)
            history.append((k, n, a))
            c.observe(k, n, a)
        for k in range(9):
            expected = tuple((sum(d == k and n > i and a >= i for d, n, a in history),
                              sum(d == k and a > i for d, n, a in history))
                             for i in range(k))
            self.assertEqual(c.counts(k), expected)
            calibrated = c.calibrate(forecast((0.5,) * k))
            for p, (n, a) in zip(calibrated.acceptance, expected, strict=True):
                self.assertAlmostEqual(p, (a + 1.5) / (n + 3))


if __name__ == "__main__":
    unittest.main()
