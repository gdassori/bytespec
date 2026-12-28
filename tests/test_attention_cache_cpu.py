"""CPU tensor controls with synthetic weights, not target hardware results."""
import importlib.util
import random
import unittest

from speculative.attention_cache_cpu import AttentionCache, TinyAttention
from speculative.cached import verify_cached_block


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class AttentionCacheTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.model = TinyAttention(13, 64)

    def assert_rows(self, actual, expected):
        self.torch.testing.assert_close(
            self.torch.tensor(actual, dtype=self.torch.float64), expected,
            rtol=1e-10, atol=1e-12)

    def test_append_and_truncate_restore_causal_rows(self):
        cache = AttentionCache(self.model, (2, 4))
        rows = cache.append((7, 8, 1))
        self.assert_rows(rows, self.model.full_logits((2, 4, 7, 8, 1))[2:])
        cache.truncate(3)
        self.assertEqual(cache.length, 3)
        self.assert_rows(cache.next_logits(), self.model.full_logits((2, 4, 7))[-1])
        rows = cache.append((5, 6))
        self.assert_rows(rows, self.model.full_logits((2, 4, 7, 5, 6))[3:])

    def test_invalid_append_preserves_state(self):
        cache = AttentionCache(self.model, (2, 4))
        before = cache.next_logits()
        for invalid in ((7, 13), (), (1,) * 63):
            with self.assertRaises(ValueError):
                cache.append(invalid)
            self.assertEqual(cache.length, 2)
            self.assertEqual(cache.next_logits(), before)
        with self.assertRaises(ValueError):
            cache.truncate(0)
        self.assertEqual(cache.next_logits(), before)

    def test_capacity_and_storage_stability(self):
        cache = AttentionCache(self.model, (2, 4))
        buffers = (cache._keys, cache._values, cache._logits)
        pointers = tuple(t.data_ptr() for t in buffers)
        self.assertEqual(tuple(t.shape[0] for t in buffers), (64, 64, 64))
        draft = (7,) * 62
        self.assert_rows(cache.append(draft),
                         self.model.full_logits((2, 4) + draft)[2:])
        self.assertEqual(cache.length, 64)
        before = cache.next_logits()
        with self.assertRaises(ValueError):
            cache.append((1,))
        self.assertEqual(cache.length, 64)
        self.assertEqual(cache.next_logits(), before)
        cache.truncate(2)
        replacement = (5, 6, 8)
        self.assert_rows(cache.append(replacement),
                         self.model.full_logits((2, 4) + replacement)[2:])
        self.assertEqual(cache.length, 5)
        cache.truncate(2)
        self.assert_rows(cache.next_logits(),
                         self.model.full_logits((2, 4))[-1])
        self.assertEqual(tuple(t.data_ptr() for t in
                               (cache._keys, cache._values, cache._logits)),
                         pointers)

    def test_failure_after_suffix_write_preserves_prefix(self):
        from unittest.mock import patch

        cache = AttentionCache(self.model, (2, 4))
        before = cache.next_logits()
        retained = tuple(t[:2].clone() for t in
                         (cache._keys, cache._values, cache._logits))
        # Force failure in output projection, after K/V suffix writes.
        bad_output = self.model._out[:1]
        with patch.object(self.model, "_out", bad_output):
            with self.assertRaises(RuntimeError):
                cache.append((7, 8))
        self.assertEqual(cache.length, 2)
        self.assertEqual(cache.next_logits(), before)
        for actual, expected in zip(
                (cache._keys, cache._values, cache._logits), retained):
            self.torch.testing.assert_close(actual[:2], expected,
                                            rtol=0, atol=0)
        self.assert_rows(cache.append((5, 6)),
                         self.model.full_logits((2, 4, 5, 6))[2:])

    def test_verifier_rollback_after_correction_failure(self):
        from unittest.mock import patch

        prefix = (2, 4)
        cache = AttentionCache(self.model, prefix)
        predict = self.model.full_logits(prefix)[-1].argmax().item()
        wrong = (predict + 1) % self.model.vocab_size
        original = self.model._project

        def fail_correction(tokens, start):
            if tuple(tokens) == (predict,):
                raise RuntimeError("Injected correction failure")
            return original(tokens, start)

        before = cache.next_logits()
        with patch.object(self.model, "_project", side_effect=fail_correction):
            with self.assertRaisesRegex(RuntimeError, "Injected correction"):
                verify_cached_block(cache, (wrong,), vocab_size=13,
                                    context_limit=64, remaining=3, eos=12)
        self.assertEqual(cache.length, len(prefix))
        self.assertEqual(cache.next_logits(), before)
        result = verify_cached_block(cache, (wrong,), vocab_size=13,
                                     context_limit=64, remaining=3, eos=12)
        self.assertEqual(result.emitted, (predict,))
        self.assert_rows(cache.next_logits(),
                         self.model.full_logits(prefix + (predict,))[-1])

    def test_seeded_generations_match_full_prefix(self):
        rng = random.Random(156)
        eos = 12

        def predict(prefix):
            return self.model.full_logits(prefix)[-1].argmax().item()

        accepted = rejected = 0
        for _ in range(120):
            prompt = [rng.randrange(eos) for _ in range(rng.randrange(1, 8))]
            budget = rng.randrange(1, 25)
            oracle = prompt.copy()
            for _ in range(budget):
                token = predict(oracle)
                oracle.append(token)
                if token == eos:
                    break
            cache = AttentionCache(self.model, prompt)
            committed = prompt.copy()
            remaining = budget
            while remaining:
                draft = []
                speculative = committed.copy()
                for _ in range(rng.randrange(1, 7)):
                    token = (predict(speculative) if rng.random() < 0.7
                             else rng.randrange(13))
                    draft.append(token)
                    speculative.append(token)
                    if token == eos:
                        break
                result = verify_cached_block(
                    cache, draft, vocab_size=13, context_limit=64,
                    remaining=remaining, eos=eos)
                accepted += result.accepted_draft_tokens
                rejected += result.rejected_index is not None
                committed.extend(result.emitted)
                remaining -= len(result.emitted)
                self.assertEqual(cache.length, len(committed))
                self.assert_rows(cache.next_logits(), self.model.full_logits(committed)[-1])
                if result.terminated:
                    break
            self.assertEqual(committed, oracle)
        self.assertGreater(accepted, 0)
        self.assertGreater(rejected, 0)


if __name__ == "__main__":
    unittest.main()
