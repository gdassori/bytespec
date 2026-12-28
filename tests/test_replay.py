"""Offline replay tests; no model, accelerator or timing claims."""
import random
import unittest
from unittest.mock import Mock

from speculative.prompt_lookup import PromptLookupDrafter
from speculative.reference import verify_greedy
from speculative.replay import replay


class ReplayTest(unittest.TestCase):
    def run_trace(self, truth, drafter=None, depth=0, prompt=(1,), budget=None):
        return replay(prompt, truth, depth=depth, vocab_size=10, context_limit=64,
                      eos=9, max_new_tokens=len(truth) if budget is None else budget, drafter=drafter)

    def test_baseline_and_empty(self):
        draft = Mock()
        result = self.run_trace((2, 3, 9), draft)
        draft.propose.assert_not_called()
        self.assertEqual(result.emitted, (2, 3, 9))
        self.assertEqual(result.summary()["verification_blocks"], 3)
        self.assertIsNone(result.summary()["acceptance_fraction"])
        self.assertIsNone(self.run_trace(()).summary()["tokens_per_block"])

    def test_reject_tail_and_restart(self):
        draft = Mock()
        draft.propose.side_effect = [(2, 8, 4), (4,)]
        result = self.run_trace((2, 3, 4, 9), draft, 3)
        self.assertEqual(result.emitted, (2, 3, 4, 9))
        self.assertEqual(draft.propose.call_args_list[1].args, ((1, 2, 3), 1, 2))
        summary = result.summary()
        self.assertEqual(summary["proposed_tokens"], 4)
        self.assertEqual(summary["discarded_proposals"], 2)
        self.assertEqual(summary["conditional_positions"], [
            {"position": 1, "reached": 2, "accepted": 2},
            {"position": 2, "reached": 1, "accepted": 0},
            {"position": 3, "reached": 0, "accepted": 0},
        ])

    def test_invalid_trace_and_proposals(self):
        for truth in ((9, 1), (10,), (True,), (1,) * 64):
            with self.subTest(truth=truth), self.assertRaises(ValueError):
                self.run_trace(truth)
        for proposal in ((2, 3, 4), (9, 2), (False,), (10,)):
            draft = Mock()
            draft.propose.return_value = proposal
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                self.run_trace((2, 3, 9), draft, 2)
        with self.assertRaises(ValueError):
            self.run_trace((2,), depth=1)

    def test_eos_rejection_and_final_budget(self):
        draft = Mock()
        draft.propose.return_value = (9,)
        result = self.run_trace((2, 9), draft, 4)
        self.assertEqual(result.emitted, (2, 9))
        self.assertEqual(result.summary()["rejected_blocks"], 1)
        draft.propose.assert_called_once_with((1,), 1, 2)

    def test_early_eos_does_not_leak_trace_length(self):
        draft = Mock()
        draft.propose.return_value = (2, 9)
        result = self.run_trace((2, 9), draft, 4, budget=10)
        draft.propose.assert_called_once_with((1,), 4, 10)
        self.assertEqual(result.blocks[0].accepted, 2)
        self.assertEqual(result.emitted, (2, 9))
        with self.assertRaises(ValueError):
            self.run_trace((2,), budget=10)

    def test_randomized_lookup_against_reference(self):
        rng = random.Random(161)
        lookup = PromptLookupDrafter(vocab_size=10, context_limit=64, eos=9)
        for _ in range(500):
            prompt = tuple(rng.randrange(9) for _ in range(rng.randrange(1, 16)))
            truth = tuple(rng.randrange(9) for _ in range(rng.randrange(20))) + (9,)
            result = self.run_trace(truth, lookup, rng.randrange(1, 9), prompt,
                                    budget=len(truth) + rng.randrange(10))
            self.assertEqual(result.emitted, truth)
            for b in result.blocks:
                # Rows after terminal EOS are unused by the greedy oracle.
                padded = truth + (0,) * (len(b.proposed) + 1)
                rows = [tuple(int(i == token) for i in range(10))
                        for token in padded[b.offset:b.offset + len(b.proposed) + 1]]
                oracle = verify_greedy(b.proposed, rows, eos=9)
                self.assertEqual(b.emitted, oracle.emitted)
                self.assertEqual(b.accepted, oracle.accepted_draft_tokens)
            stats = result.summary()
            self.assertEqual(stats["proposed_tokens"],
                             stats["accepted_tokens"] + stats["discarded_proposals"])
            self.assertLessEqual(stats["verification_blocks"], len(truth))


if __name__ == "__main__":
    unittest.main()
