"""Deterministic incremental-cache controls (no physical KV or NPU claim)."""
import random
import unittest

from speculative.cached import verify_cached_block

VOCAB = 11
EOS = 10


def prediction(prefix):
    return sum((i + 1) * token for i, token in enumerate(prefix)) % VOCAB


class FakeCache:
    def __init__(self, prefix):
        self.tokens = list(prefix)
        self.calls = []
        self.fail_on = None
        self.fail_rollback = False

    @property
    def length(self):
        return len(self.tokens)

    def next_logits(self):
        chosen = prediction(self.tokens)
        return [float(i == chosen) for i in range(VOCAB)]

    def append(self, tokens):
        self.calls.append(("append", tokens))
        rows = []
        for token in tokens:
            self.tokens.append(token)
            if token == self.fail_on:
                raise RuntimeError("partial append")
            rows.append(self.next_logits())
        return rows

    def truncate(self, length):
        self.calls.append(("truncate", length))
        if self.fail_rollback:
            raise RuntimeError("rollback failure")
        del self.tokens[length:]


def verify(cache, draft, remaining=20, context_limit=100):
    return verify_cached_block(cache, draft, vocab_size=VOCAB, eos=EOS,
                               remaining=remaining, context_limit=context_limit)


class CachedTests(unittest.TestCase):
    def test_rejection_discards_suffix_and_commits_correction(self):
        cache = FakeCache([1])
        result = verify(cache, [1, 0, 7])
        self.assertEqual(result.emitted, (1, 3))
        self.assertEqual(result.rejected_index, 1)
        self.assertEqual(cache.tokens, [1, 1, 3])
        self.assertEqual(cache.calls, [
            ("append", (1, 0, 7)), ("truncate", 2), ("append", (3,))
        ])

    def test_all_accept_bonus_and_accepted_eos(self):
        cache = FakeCache([1])
        result = verify(cache, [1, 3])
        self.assertEqual(result.emitted, (1, 3, 1))
        self.assertEqual(cache.tokens, [1, 1, 3, 1])
        self.assertEqual(len(cache.calls), 2)
        cache = FakeCache([1, 0, 3])
        self.assertEqual(prediction(cache.tokens), EOS)
        result = verify(cache, [EOS])
        self.assertTrue(result.terminated)
        self.assertEqual(cache.calls, [("append", (EOS,))])

    def test_budget_and_context(self):
        cache = FakeCache([1])
        self.assertEqual(verify(cache, [1, 3], remaining=0).emitted, ())
        self.assertEqual(cache.calls, [])
        self.assertEqual(verify(cache, [1, 3], context_limit=2).emitted, (1,))
        self.assertEqual(cache.calls, [("append", (1,))])

    def test_partial_failure_rolls_back(self):
        cache = FakeCache([1])
        cache.fail_on = 7
        with self.assertRaisesRegex(RuntimeError, "partial append"):
            verify(cache, [1, 7, 0])
        self.assertEqual(cache.tokens, [1])
        cache.fail_on = None
        self.assertEqual(verify(cache, [1]).emitted, (1, 3))

    def test_failed_rollback_is_explicit(self):
        cache = FakeCache([1])
        cache.fail_on = 7
        cache.fail_rollback = True
        with self.assertRaisesRegex(RuntimeError, "discard backend"):
            verify(cache, [7])

    def test_seeded_generations_match_sequential_oracle(self):
        rng = random.Random(156)
        for _ in range(500):
            prompt = [rng.randrange(EOS) for _ in range(rng.randrange(1, 8))]
            budget = rng.randrange(1, 40)
            oracle = prompt.copy()
            for _ in range(budget):
                token = prediction(oracle)
                oracle.append(token)
                if token == EOS:
                    break
            cache = FakeCache(prompt)
            remaining = budget
            while remaining:
                draft = []
                prefix = cache.tokens.copy()
                for _ in range(rng.randrange(8)):
                    token = (prediction(prefix) if rng.random() < 0.7
                             else rng.randrange(VOCAB))
                    draft.append(token)
                    prefix.append(token)
                    if token == EOS:
                        break
                result = verify(cache, draft, remaining=remaining)
                remaining -= len(result.emitted)
                if result.terminated:
                    break
            self.assertEqual(cache.tokens, oracle)


if __name__ == "__main__":
    unittest.main()
