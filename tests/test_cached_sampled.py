"""Offline synthetic controls for sampled transactional verification."""
import math
from collections import Counter
from random import Random
import unittest

from speculative.cached_sampled import verify_cached_sampled_block
from speculative.reference import sample


class Cache:
    def __init__(self, prefix=(0,)):
        self.tokens = list(prefix)
        self.calls = []
        self.fail_token = None
        self.fail_rollback = False

    @property
    def length(self):
        return len(self.tokens)

    def next_logits(self):
        return tuple(math.log(x) for x in self.weights(self.tokens[-1]))

    @staticmethod
    def weights(last):
        return (0.7, 0.2, 0.1) if last == 0 else (0.2, 0.6, 0.2)

    def append(self, tokens):
        self.calls.append(("append", tokens))
        rows = []
        for token in tokens:
            self.tokens.append(token)
            if token == self.fail_token:
                raise RuntimeError("partial append")
            rows.append(self.next_logits())
        return rows

    def truncate(self, length):
        self.calls.append(("truncate", length))
        if self.fail_rollback:
            raise RuntimeError("rollback failure")
        del self.tokens[length:]


def verify(cache, draft, weights, rng, remaining=8, context_limit=32):
    return verify_cached_sampled_block(
        cache, draft, weights, rng, vocab_size=3, eos=2,
        context_limit=context_limit, remaining=remaining)


class CachedSampledTests(unittest.TestCase):
    def test_rejection_commits_only_residual_correction(self):
        cache = Cache()
        result = verify(cache, (1, 0), ((0, 1, 0), (1, 0, 0)), Random(0))
        self.assertEqual(result.rejected_index, 0)
        self.assertEqual(result.accepted_draft_tokens, 0)
        self.assertIn(result.emitted[0], (0, 2))
        self.assertEqual(cache.tokens, [0, *result.emitted])
        self.assertEqual(cache.calls, [
            ("append", (1, 0)), ("truncate", 1),
            ("append", result.emitted),
        ])

    def test_bonus_and_accepted_eos(self):
        cache = Cache()
        result = verify(cache, (0,), ((0.7, 0.2, 0.1),), Random(0))
        self.assertEqual(result.accepted_draft_tokens, 1)
        self.assertEqual(len(result.emitted), 2)
        self.assertEqual(cache.tokens, [0, *result.emitted])
        cache = Cache()
        result = verify(cache, (2,), ((0.7, 0.2, 0.1),), Random(0))
        self.assertTrue(result.terminated)
        self.assertEqual(result.emitted, (2,))
        self.assertEqual(cache.calls, [("append", (2,))])

    def test_budget_and_invalid_draft(self):
        cache = Cache()
        rng = Random(7)
        state = rng.getstate()
        self.assertEqual(verify(cache, (0,), ((1, 0, 0),), rng,
                                remaining=0).emitted, ())
        self.assertEqual(rng.getstate(), state)
        for draft, weights in [((1,), ((1, 0, 0),)),
                               ((0,), ((1, 0),)),
                               ((2, 0), ((0, 0, 1), (1, 0, 0)))]:
            with self.assertRaises(ValueError):
                verify(cache, draft, weights, rng)
        self.assertEqual(cache.calls, [])
        self.assertEqual(rng.getstate(), state)
        result = verify(cache, (0,), ((1, 0, 0),), rng, context_limit=2)
        self.assertEqual(len(result.emitted), 1)
        self.assertEqual(cache.calls, [("append", result.emitted)])

    def test_failure_after_random_draw_restores_rng_and_cache(self):
        cache = Cache()
        rng = Random(0)
        state = rng.getstate()
        cache.fail_token = 1
        # The bonus for seed zero is token 1 after accepting proposal 0.
        with self.assertRaisesRegex(RuntimeError, "partial append"):
            verify(cache, (0,), ((0.7, 0.2, 0.1),), rng)
        self.assertEqual(cache.tokens, [0])
        self.assertEqual(rng.getstate(), state)
        cache.fail_token = None
        result = verify(cache, (0,), ((0.7, 0.2, 0.1),), rng)
        self.assertEqual(result.emitted, (0, 1))

    def test_partial_draft_failure_and_failed_rollback(self):
        cache = Cache()
        rng = Random(0)
        state = rng.getstate()
        cache.fail_token = 1
        with self.assertRaisesRegex(RuntimeError, "partial append"):
            verify(cache, (0, 1), ((1, 0, 0), (0, 1, 0)), rng)
        self.assertEqual(cache.tokens, [0])
        self.assertEqual(rng.getstate(), state)
        cache.fail_rollback = True
        with self.assertRaisesRegex(RuntimeError, "discard backend"):
            verify(cache, (1,), ((0, 1, 0),), rng)
        self.assertEqual(rng.getstate(), state)

    def test_seeded_conditional_joint_distribution(self):
        # Compare complete two-token-or-EOS trajectories, not just marginals.
        rng = Random(156)
        q = (0.15, 0.75, 0.1)
        counts = Counter()
        trials = 16000
        for _ in range(trials):
            cache = Cache()
            emitted = []
            while len(emitted) < 2:
                remaining = 2 - len(emitted)
                draft = (sample(q, rng),) if remaining > 1 else ()
                result = verify(cache, draft, (q,) if draft else (), rng,
                                remaining=remaining)
                emitted.extend(result.emitted)
                self.assertEqual(cache.tokens, [0, *emitted])
                if result.terminated:
                    break
            counts[tuple(emitted)] += 1
        expected = {(2,): 0.1}
        for first in (0, 1):
            for second in range(3):
                expected[first, second] = Cache.weights(0)[first] * Cache.weights(first)[second]
        self.assertEqual(set(counts), set(expected))
        for path, probability in expected.items():
            self.assertAlmostEqual(counts[path] / trials, probability, delta=0.015)
