import random
import unittest
from collections import Counter

from speculative.reference import normalize, sample, verify_greedy, verify_sampled


class ReferenceVerifierTest(unittest.TestCase):
    def test_greedy_accept_and_bonus(self):
        result = verify_greedy([0, 1], [[1, 0], [0, 1], [1, 0]])
        self.assertEqual(result.emitted, (0, 1, 0))
        self.assertEqual(result.accepted_draft_tokens, 2)
        self.assertIsNone(result.rejected_index)

    def test_greedy_reject_and_discard_tail(self):
        result = verify_greedy([0, 1], [[0, 1], [1, 0], [1, 0]])
        self.assertEqual(result.emitted, (1,))
        self.assertEqual(result.rejected_index, 0)

    def test_eos_and_empty_draft(self):
        result = verify_greedy([1], [[0, 1], [1, 0]], eos=1)
        self.assertTrue(result.terminated)
        self.assertEqual(result.emitted, (1,))
        self.assertEqual(verify_greedy([], [[0, 1]]).emitted, (1,))
        sampled = verify_sampled([], [], [[0, 1]], random.Random(1), eos=1)
        self.assertTrue(sampled.terminated)
        self.assertEqual(sampled.emitted, (1,))

    def test_sampled_rejection_uses_positive_residual(self):
        result = verify_sampled([0], [[1, 0, 0]], [[0, 0.25, 0.75], [1, 0, 0]], random.Random(8))
        self.assertIn(result.emitted[0], (1, 2))
        self.assertEqual(result.rejected_index, 0)
        self.assertEqual(result.accepted_draft_tokens, 0)

    def test_sampled_all_accepts_and_bonus(self):
        result = verify_sampled([0, 1], [[1, 0], [0, 1]],
                                [[1, 0], [0, 1], [1, 0]], random.Random(8))
        self.assertEqual(result.emitted, (0, 1, 0))
        self.assertEqual(result.accepted_draft_tokens, 2)

    def test_sampled_accepted_eos_has_no_bonus(self):
        result = verify_sampled([1], [[0, 1]], [[0, 1], [1, 0]], random.Random(9), eos=1)
        self.assertEqual(result.emitted, (1,))
        self.assertTrue(result.terminated)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            verify_greedy([0], [[1, 0]])
        with self.assertRaises(ValueError):
            verify_greedy([2], [[1, 0], [1, 0]])
        with self.assertRaises(ValueError):
            verify_greedy([1, 0], [[1, 0]] * 3, eos=1)
        with self.assertRaises(ValueError):
            verify_sampled([0], [[0, 1]], [[1, 0], [0, 1]], random.Random(0))
        with self.assertRaises(ValueError):
            sample([float("nan"), 1], random.Random(0))
        with self.assertRaises(ValueError):
            sample([0, 0], random.Random(0))

    def test_extreme_finite_weights_normalize(self):
        self.assertEqual(normalize([1e308, 1e308, 0]), (0.5, 0.5, 0.0))
        self.assertEqual(normalize([1e-320, 1e-320]), (0.5, 0.5))

    def test_first_token_matches_target_distribution(self):
        p, q = (0.1, 0.3, 0.6), (0.7, 0.2, 0.1)
        rng = random.Random(23)
        n = 20000
        counts = Counter()
        for _ in range(n):
            proposed = sample(q, rng)
            result = verify_sampled([proposed], [q], [p, p], rng)
            counts[result.emitted[0]] += 1
        for token, expected in enumerate(p):
            self.assertLess(abs(counts[token] / n - expected), 0.012)

    def test_two_token_joint_distribution_after_restarts(self):
        # Both models are conditional on the previous token.
        p = ((0.8, 0.2), (0.3, 0.7))
        q = ((0.3, 0.7), (0.9, 0.1))
        rng = random.Random(29)
        counts = Counter()
        for _ in range(16000):
            prefix = [0]
            while len(prefix) < 3:
                initial = prefix[-1]
                draft_first = sample(q[initial], rng)
                draft_second = sample(q[draft_first], rng)
                block = [draft_first, draft_second]
                result = verify_sampled(
                    block, [q[initial], q[draft_first]],
                    [p[initial], p[draft_first], p[draft_second]], rng,
                )
                prefix.extend(result.emitted)
            counts[tuple(prefix[1:3])] += 1
        for first in range(2):
            for second in range(2):
                expected = p[0][first] * p[first][second]
                self.assertLess(abs(counts[first, second] / 16000 - expected), 0.015)


if __name__ == "__main__":
    unittest.main()
