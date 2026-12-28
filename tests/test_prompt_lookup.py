"""Deterministic prompt-lookup tests, including a separate matching oracle."""
import random
import unittest

from speculative.prompt_lookup import PromptLookupDrafter
from speculative.reference import verify_greedy


class PromptLookupTest(unittest.TestCase):
    def setUp(self):
        self.draft = PromptLookupDrafter(vocab_size=10, context_limit=64, eos=9)

    def test_longest_match_then_recent(self):
        self.assertEqual(self.draft.propose([1, 2, 3, 4, 2, 5, 1, 2], 2, 3), (3, 4))
        self.assertEqual(self.draft.propose([1, 2, 3, 1, 2, 4, 1, 2], 2, 3), (4, 1))

    def test_overlap_and_no_match(self):
        self.assertEqual(self.draft.propose([1, 1, 1], 4, 5), (1,))
        self.assertEqual(self.draft.propose([1, 2, 3], 4, 5), ())
        self.assertEqual(self.draft.propose([1], 4, 5), ())

    def test_eos_and_budget(self):
        prefix = [1, 2, 9, 3, 1]
        self.assertEqual(self.draft.propose(prefix, 4, 5), (2, 9))
        self.assertEqual(self.draft.propose(prefix, 4, 2), (2,))
        self.assertEqual(self.draft.propose(prefix, 4, 1), ())
        small = PromptLookupDrafter(vocab_size=10, context_limit=6, eos=9)
        self.assertEqual(small.propose(prefix, 4, 5), ())

    def test_invalid_inputs(self):
        for prefix, depth, remaining in (([], 1, 2), ([True], 1, 2), ([10], 1, 2),
                                         ([1] * 65, 1, 2), ([1], -1, 2), ([1], 1, True)):
            with self.subTest(prefix=prefix, depth=depth, remaining=remaining):
                with self.assertRaises(ValueError):
                    self.draft.propose(prefix, depth, remaining)
        with self.assertRaises(ValueError):
            PromptLookupDrafter(vocab_size=10, context_limit=64, eos=9, max_ngram=0)

    def test_randomized_matching(self):
        rng = random.Random(158)
        for _ in range(500):
            history = tuple(rng.randrange(10) for _ in range(rng.randrange(1, 40)))
            depth = rng.randrange(1, 8)
            remaining = rng.randrange(2, 12)
            scores = []
            for end in range(1, len(history)):
                match = 0
                while (match < 4 and match < end and
                       history[end - match - 1] == history[-match - 1]):
                    match += 1
                if match:
                    scores.append((match, end))
            expected = ()
            if scores:
                _, end = max(scores)
                expected = history[end:end + min(depth, remaining - 1)]
                if 9 in expected:
                    expected = expected[:expected.index(9) + 1]
            self.assertEqual(self.draft.propose(history, depth, remaining), expected)

    def test_restart_and_target_equivalence(self):
        prefix = (1, 2, 3, 4, 1)
        continuation = (2, 8, 1, 2, 8, 9)
        committed = prefix
        accepted = rejected = 0
        while len(committed) - len(prefix) < len(continuation):
            offset = len(committed) - len(prefix)
            proposed = self.draft.propose(committed, 4, len(continuation) - offset)
            # A position-only synthetic target has valid rows even off the true path.
            rows = [tuple(int(i == token) for i in range(10))
                    for token in continuation[offset:offset + len(proposed) + 1]]
            result = verify_greedy(proposed, rows, eos=9)
            committed += result.emitted
            accepted += result.accepted_draft_tokens
            rejected += result.rejected_index is not None
            if result.terminated:
                break
        self.assertEqual(committed, prefix + continuation)
        self.assertGreater(accepted, 0)
        self.assertGreater(rejected, 0)


if __name__ == "__main__":
    unittest.main()
