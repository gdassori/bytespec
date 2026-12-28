"""CPU-only integration tests with synthetic token traces and modeled costs."""
import random
import unittest
from unittest.mock import Mock

from speculative.depth import Forecast
from speculative.exploration import ExplorationController
from speculative.replay import replay


def forecast(depth=0, cost=100):
    return Forecast((0.99,) * depth, 0, cost, 0, 0, 100, 100, 100)


class AdaptiveReplayTest(unittest.TestCase):
    def run_trace(self, truth, controller, drafter, *, budget=None, context=64,
                  priors=None, **kwargs):
        return replay((1,), truth, vocab_size=10, context_limit=context, eos=9,
                      max_new_tokens=len(truth) if budget is None else budget,
                      drafter=drafter, controller=controller,
                      forecasts=[forecast(), forecast(2, 130)] if priors is None else priors,
                      **kwargs)

    def test_fallback_probe_recovery_and_cost(self):
        controller = ExplorationController(interval=3, max_zero_accepts=1,
                                           prior_strength=1000000)
        draft = Mock()
        draft.propose.side_effect = [(8, 8), (2, 2), (2, 2)]
        result = self.run_trace((2,) * 8, controller, draft)
        self.assertEqual(result.emitted, (2,) * 8)
        stats = result.summary()
        self.assertEqual(stats["requested_depths"], [2, 0, 2, 2])
        self.assertEqual(stats["exploratory_blocks"], 1)
        self.assertAlmostEqual(stats["modeled_seconds"], 4.9)
        self.assertEqual(stats["modeled_logical_bytes"], 490)
        self.assertEqual(controller.completed_blocks, 4)
        self.assertEqual(controller.counts(2), ((3, 2), (2, 2)))
        self.assertEqual(draft.propose.call_args_list[1].args, ((1, 2, 2), 2, 6))

    def test_early_eos_and_short_proposal(self):
        controller = ExplorationController(interval=None)
        draft = Mock()
        draft.propose.return_value = (9,)
        result = self.run_trace((9,), controller, draft, budget=10)
        draft.propose.assert_called_once_with((1,), 2, 10)
        self.assertEqual(result.emitted, (9,))
        self.assertEqual(controller.counts(2), ((1, 1), (0, 0)))
        self.assertEqual(result.summary()["modeled_logical_bytes"], 130)

    def test_invalid_proposal_aborts_and_preserves_prior_blocks(self):
        controller = ExplorationController(interval=None)
        draft = Mock()
        draft.propose.side_effect = [(2, 2), (True,)]
        with self.assertRaises(ValueError):
            self.run_trace((2,) * 6, controller, draft)
        self.assertEqual(controller.completed_blocks, 1)
        self.assertEqual(controller.counts(2), ((1, 1), (1, 1)))
        result = self.run_trace((2,), controller, draft)
        self.assertEqual(result.summary()["requested_depths"], [0])
        self.assertEqual(controller.completed_blocks, 2)

    def test_configuration_and_empty_trace(self):
        controller = ExplorationController()
        draft = Mock()
        for kwargs in ({"depth": 1}, {"priors": []}, {"min_speedup": 0}):
            with self.assertRaises(ValueError):
                self.run_trace((), controller, draft, **kwargs)
        result = self.run_trace((), controller, draft)
        self.assertEqual(result.summary()["requested_depths"], [])
        self.assertIsNone(result.summary()["modeled_seconds_per_token"])
        self.assertEqual(controller.completed_blocks, 0)
        draft.propose.assert_not_called()

    def test_matched_fixed_and_adaptive_costs(self):
        priors = [forecast(), forecast(1, 115), forecast(2, 130)]
        draft = Mock()
        draft.propose.side_effect = lambda prefix, k, remaining: (2,) * k
        common = dict(vocab_size=10, context_limit=6, eos=9, max_new_tokens=20,
                      drafter=draft, forecasts=priors)
        truth = (2,) * 5
        baseline = replay((1,), truth, depth=0, **common)
        fixed = replay((1,), truth, depth=2, **common)
        adaptive = replay((1,), truth, controller=ExplorationController(interval=None),
                          **common)
        self.assertEqual(baseline.emitted, fixed.emitted)
        self.assertEqual(fixed.emitted, adaptive.emitted)
        self.assertEqual(baseline.summary()["modeled_logical_bytes"], 500)
        self.assertEqual(fixed.summary()["requested_depths"], [2, 1])
        self.assertEqual(adaptive.summary()["requested_depths"], [2, 1])
        self.assertEqual(fixed.summary()["modeled_logical_bytes"], 245)
        self.assertEqual(adaptive.summary()["modeled_logical_bytes"], 245)
        with self.assertRaises(ValueError):
            replay((1,), truth, depth=2, **{**common, "forecasts": priors[::2]})

    def test_randomized_budget_and_causal_counts(self):
        rng = random.Random(160161)
        priors = [forecast(), forecast(1, 115), forecast(2, 130)]
        for _ in range(500):
            truth = tuple(rng.randrange(9) for _ in range(rng.randrange(30))) + (9,)
            budget = len(truth) + rng.randrange(5)
            controller = ExplorationController(interval=3, window=4, max_zero_accepts=2)
            draft = Mock()

            def propose(prefix, depth, remaining):
                self.assertEqual(prefix, (1,) + truth[:len(prefix) - 1])
                self.assertLess(depth, remaining)
                return tuple(rng.randrange(9) for _ in range(rng.randrange(depth + 1)))

            draft.propose.side_effect = propose
            result = self.run_trace(truth, controller, draft, budget=budget, priors=priors)
            self.assertEqual(result.emitted, truth)
            self.assertEqual(len(result.blocks), len(result.decisions))
            self.assertEqual(controller.completed_blocks, len(result.blocks))
            for block, decision in zip(result.blocks, result.decisions, strict=True):
                k = decision.estimate.depth
                self.assertLess(k, budget - block.offset)
                self.assertLessEqual(len(block.proposed), k)
            for k in (1, 2):
                recent = [b for b, d in zip(result.blocks, result.decisions, strict=True)
                          if d.estimate.depth == k and b.proposed][-4:]
                expected = tuple((sum(len(b.proposed) > i and b.accepted >= i for b in recent),
                                  sum(b.accepted > i for b in recent)) for i in range(k))
                self.assertEqual(controller.counts(k), expected)


if __name__ == "__main__":
    unittest.main()
