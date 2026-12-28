"""Causal policy tests and synthetic (not hardware) cost comparisons."""
import random
import unittest

from speculative.depth import Forecast, evaluate
from speculative.exploration import ExplorationController


def forecast(depth=0, p=0.0, cost=100):
    return Forecast((p,) * depth, 0, cost, 0, 0, 100, 100, 100)


def replay(interval, fixed_depth=None, *, switch_at=40):
    # The outcome is a deterministic function of the emitted prefix length.
    # No policy receives the regime label or the current outcome in advance.
    candidates = [forecast(), forecast(2, 0.1, 130)]
    controller = ExplorationController(prior_strength=2, interval=interval)
    emitted = 0
    cost = 0.0
    choices = []
    while emitted < 240:
        remaining = 240 - emitted
        if fixed_depth is None:
            decision = controller.choose(candidates, remaining_tokens=remaining)
            depth = decision.estimate.depth
            exploratory = decision.exploratory
        else:
            depth = fixed_depth if fixed_depth < remaining else 0
            exploratory = False
        accepted = depth if emitted >= switch_at else 0
        if fixed_depth is None:
            controller.observe(proposed=depth, accepted=accepted)
        choices.append((emitted, depth, exploratory))
        emitted += accepted + 1
        cost += evaluate(next(f for f in candidates if f.depth == depth)).seconds
    return cost, choices


class ExplorationTest(unittest.TestCase):
    def test_round_robin_and_interval(self):
        c = ExplorationController(interval=3)
        priors = [forecast(3, cost=150), forecast(), forecast(1, cost=120)]
        probes = []
        for i in range(12):
            d = c.choose(priors, remaining_tokens=10)
            self.assertEqual(d.exploratory, (i + 1) % 3 == 0)
            self.assertEqual(d.preferred_depth, 0)
            if d.exploratory:
                probes.append(d.estimate.depth)
            c.observe(proposed=d.estimate.depth, accepted=0)
        self.assertEqual(probes, [1, 3, 1, 3])
        self.assertEqual((c.completed_blocks, c.exploratory_blocks), (12, 4))

    def test_budget_and_cost_ceiling(self):
        c = ExplorationController(interval=2, max_probe_cost_ratio=1.5)
        priors = [forecast(), forecast(1, cost=151), forecast(2, cost=150)]
        for budget in (10, 2, 10, 3):
            d = c.choose(priors, remaining_tokens=budget)
            c.observe(proposed=d.estimate.depth, accepted=0)
        self.assertTrue(d.exploratory)
        self.assertEqual(d.estimate.depth, 2)
        self.assertEqual(c.exploratory_blocks, 1)

    def test_transaction_and_abort(self):
        c = ExplorationController(interval=2)
        priors = [forecast(), forecast(2, cost=130)]
        c.choose(priors, remaining_tokens=5)
        with self.assertRaises(RuntimeError):
            c.choose(priors, remaining_tokens=5)
        with self.assertRaises(ValueError):
            c.observe(proposed=1, accepted=0)
        self.assertEqual(c.completed_blocks, 0)
        c.observe(proposed=0, accepted=0)
        probe = c.choose(priors, remaining_tokens=5)
        self.assertTrue(probe.exploratory)
        c.abort()
        self.assertEqual(c.counts(2), ((0, 0), (0, 0)))
        self.assertEqual(c.choose(priors, remaining_tokens=5), probe)
        c.observe(proposed=1, accepted=1)
        self.assertEqual(c.counts(2), ((1, 1), (0, 0)))
        with self.assertRaises(RuntimeError):
            c.observe(proposed=0, accepted=0)

    def test_invalid_configuration_and_inputs(self):
        for interval in (0, 1, True, 2.5):
            with self.assertRaises(ValueError):
                ExplorationController(interval=interval)
        for ratio in (0.9, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                ExplorationController(max_probe_cost_ratio=ratio)
        c = ExplorationController()
        for priors in ([], [forecast(1)], [forecast(), forecast()]):
            with self.assertRaises(ValueError):
                c.choose(priors, remaining_tokens=3)
        self.assertEqual(c.completed_blocks, 0)
        self.assertEqual(c.choose([forecast()], remaining_tokens=3).estimate.depth, 0)

    def test_randomized_schedule_invariants(self):
        rng = random.Random(160)
        c = ExplorationController(interval=7, max_probe_cost_ratio=1.4)
        for i in range(500):
            remaining = rng.randrange(1, 8)
            priors = [forecast()] + [forecast(k, rng.random(), rng.randrange(100, 201))
                                     for k in range(1, 6)]
            rng.shuffle(priors)
            d = c.choose(priors, remaining_tokens=remaining)
            self.assertLess(d.estimate.depth, remaining)
            if d.exploratory:
                self.assertEqual((i + 1) % 7, 0)
                self.assertLessEqual(d.estimate.seconds, 1.4)
                self.assertNotEqual(d.estimate.depth, d.preferred_depth)
            else:
                self.assertEqual(d.estimate.depth, d.preferred_depth)
            n = rng.randrange(d.estimate.depth + 1)
            c.observe(proposed=n, accepted=rng.randrange(n + 1))
        self.assertLessEqual(c.exploratory_blocks, 500 // 7)

    def test_recovery_after_regime_change(self):
        disabled, no_probes = replay(None)
        enabled, probes = replay(8)
        self.assertTrue(all(k == 0 for _, k, _ in no_probes))
        self.assertTrue(any(k == 2 and not exploratory for t, k, exploratory in probes if t >= 40))
        self.assertLess(enabled, disabled)
        self.assertLess(enabled, replay(None, fixed_depth=0)[0])
        # Fixed depth wins if the workload is favorable from the start.
        self.assertGreater(replay(8, switch_at=0)[0],
                           replay(None, fixed_depth=2, switch_at=0)[0])
        # On an entirely unfavorable trace, probes incur a bounded modeled cost.
        poor_cost, poor_choices = replay(8, switch_at=240)
        self.assertEqual(len(poor_choices), 240)
        self.assertEqual(sum(probe for _, _, probe in poor_choices), 29)
        self.assertAlmostEqual(poor_cost, 240 + 29 * 0.3)


if __name__ == '__main__':
    unittest.main()
