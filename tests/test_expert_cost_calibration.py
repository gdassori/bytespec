"""Causal logical expert-cost calibration, not hardware measurements."""
import importlib.util
import unittest

from speculative.depth import Forecast
from speculative.exploration import ExplorationController
from speculative.moe_attention_cpu import MoEAttentionCache, TinyMoEAttention


def forecast(depth, expert_bytes):
    return Forecast((1.0,) * depth, 0, expert_bytes, 0, 0.1, 100, 100, 100)


class ExpertCostTests(unittest.TestCase):
    def test_expensive_drafts_fall_back_and_baseline_is_calibrated(self):
        controller = ExplorationController(interval=None, expert_cost_window=2)
        priors = [forecast(0, 100), forecast(2, 100)]
        first = controller.choose(priors, remaining_tokens=10)
        self.assertEqual(first.estimate.depth, 2)
        self.assertEqual(first.estimate.bytes, 100)
        controller.observe(proposed=2, accepted=2, observed_expert_bytes=500)
        second = controller.choose(priors, remaining_tokens=10)
        self.assertEqual(second.estimate.depth, 0)
        controller.observe(proposed=0, accepted=0, observed_expert_bytes=300)
        third = controller.choose(priors, remaining_tokens=10)
        self.assertEqual(third.estimate.depth, 2)
        self.assertEqual(third.estimate.bytes, 500)
        controller.abort()

    def test_window_rounding_and_short_proposals(self):
        controller = ExplorationController(interval=None, expert_cost_window=2)
        priors = [forecast(0, 1000), forecast(2, 100)]
        for observed, expected in ((101, 100), (102, 101), (105, 102)):
            d = controller.choose(priors, remaining_tokens=10)
            self.assertEqual((d.estimate.depth, d.estimate.bytes), (2, expected))
            controller.observe(proposed=2, accepted=2, observed_expert_bytes=observed)
        for proposed, observed in ((1, 9999), (0, 9999), (2, None)):
            d = controller.choose(priors, remaining_tokens=10)
            self.assertEqual(d.estimate.bytes, 104)
            controller.observe(proposed=proposed, accepted=proposed,
                               observed_expert_bytes=observed)
        d = controller.choose(priors, remaining_tokens=10)
        self.assertEqual(d.estimate.bytes, 104)
        controller.abort()
        self.assertEqual(controller.choose(priors, remaining_tokens=10), d)

    def test_invalid_inputs_are_atomic_and_default_is_unchanged(self):
        for invalid in (0, -1, True, 2.5, 1_000_001):
            with self.assertRaises(ValueError):
                ExplorationController(expert_cost_window=invalid)
        priors = [forecast(0, 100)]
        for window in (None, 2):
            c = ExplorationController(interval=None, expert_cost_window=window)
            original = c.choose(priors, remaining_tokens=1)
            for invalid in (-1, True, 1.5, float("nan"), 2**63):
                with self.assertRaises(ValueError):
                    c.observe(proposed=0, accepted=0, observed_expert_bytes=invalid)
            with self.assertRaises(ValueError):
                c.observe(proposed=1, accepted=0, observed_expert_bytes=0)
            self.assertEqual(c.completed_blocks, 0)
            if window is None:
                with self.assertRaises(ValueError):
                    c.observe(proposed=0, accepted=0, observed_expert_bytes=0)
                c.observe(proposed=0, accepted=0)
                self.assertEqual(c.choose(priors, remaining_tokens=1), original)
            else:
                c.observe(proposed=0, accepted=0, observed_expert_bytes=0)
                with self.assertRaises(ValueError):
                    c.choose([forecast(0, -1)], remaining_tokens=1)
                self.assertEqual(c.choose(priors, remaining_tokens=1).estimate.bytes, 0)

    def test_zero_observation_cannot_create_zero_execution_time(self):
        c = ExplorationController(interval=None, expert_cost_window=2)
        priors = [Forecast((), 0, 100, 0, 0, 100, 100, 100)]
        first = c.choose(priors, remaining_tokens=1)
        c.observe(proposed=0, accepted=0, observed_expert_bytes=0)
        self.assertEqual(c.choose(priors, remaining_tokens=1), first)

    def test_cost_controls_probe_ceiling(self):
        c = ExplorationController(interval=2, max_probe_cost_ratio=2,
                                  expert_cost_window=1)
        priors = [forecast(0, 100), forecast(1, 100)]
        first = c.choose(priors, remaining_tokens=5)
        self.assertEqual(first.estimate.depth, 1)
        c.observe(proposed=1, accepted=1, observed_expert_bytes=500)
        for _ in range(5):
            d = c.choose(priors, remaining_tokens=5)
            self.assertEqual(d.estimate.depth, 0)
            self.assertFalse(d.exploratory)
            c.observe(proposed=0, accepted=0, observed_expert_bytes=100)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_cpu_moe_observation_includes_rejected_work(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        model = TinyMoEAttention(13, 32)
        prompt = (2, 4)
        first = model.full_logits(prompt)[-1].argmax().item()
        wrong = (first + 1) % 13
        eos = next(t for t in range(13) if t not in (first, wrong))
        cache = MoEAttentionCache(model, prompt)
        c = ExplorationController(interval=None, expert_cost_window=2)
        priors = [forecast(0, 100000), forecast(2, 100)]
        d = c.choose(priors, remaining_tokens=5)
        self.assertEqual(d.estimate.depth, 2)
        proposed = (wrong, wrong)
        trace = cache.verify_with_traffic(proposed, remaining=5, eos=eos)
        self.assertEqual(trace.result.emitted, (first,))
        self.assertEqual(trace.result.accepted_draft_tokens, 0)
        self.assertEqual([len(p.routes) for p in trace.passes], [2, 1])
        actual = sum(p.traffic.union_bytes for p in trace.passes)
        c.observe(proposed=len(proposed), accepted=trace.result.accepted_draft_tokens,
                  observed_expert_bytes=actual)
        d = c.choose(priors, remaining_tokens=4)
        self.assertEqual(d.estimate.depth, 2)
        self.assertEqual(d.estimate.bytes, actual)
        self.assertEqual(cache.length, len(prompt) + 1)


if __name__ == "__main__":
    unittest.main()
