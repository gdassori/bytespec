import random
import unittest
from importlib.util import find_spec

from speculative.cached_generate import generate_cached


class Target:
    def __init__(self, prompt):
        self.tokens = list(prompt)

    @property
    def length(self):
        return len(self.tokens)

    def next_logits(self):
        # Prefix-dependent predictions expose accidental reuse of rejected state.
        token = (sum(self.tokens) + len(self.tokens)) % 11
        return tuple(float(i == token) for i in range(11))

    def append(self, tokens):
        rows = []
        for token in tokens:
            self.tokens.append(token)
            rows.append(self.next_logits())
        return rows

    def truncate(self, length):
        del self.tokens[length:]


class Draft:
    def __init__(self, rng, exact=False):
        self.rng = rng
        self.exact = exact
        self.calls = []

    def propose(self, prefix, depth, remaining):
        self.calls.append((tuple(prefix), depth, remaining))
        proposed = []
        for _ in range(depth):
            token = ((sum(prefix) + sum(proposed) + len(prefix) + len(proposed)) % 11
                     if self.exact else self.rng.randrange(11))
            proposed.append(token)
            if token == 10:
                break
        return proposed


class CachedGenerateTests(unittest.TestCase):
    def run_model(self, target, prompt=(1, 2), **kwargs):
        return generate_cached(target, prompt, vocab_size=11, context_limit=24,
                               eos=10, **kwargs)

    def test_seeded_parity_and_committed_prefixes(self):
        rng = random.Random(161)
        for _ in range(300):
            prompt = tuple(rng.randrange(10) for _ in range(rng.randrange(1, 8)))
            budget = rng.randrange(25)
            control = Target(prompt)
            baseline = self.run_model(control, prompt, depth=0, max_new_tokens=budget)
            for exact in (False, True):
                target = Target(prompt)
                draft = Draft(rng, exact=exact)
                result = self.run_model(target, prompt, depth=rng.randrange(1, 8),
                                        max_new_tokens=budget, drafter=draft)
                self.assertEqual(result.emitted, baseline.emitted)
                self.assertEqual(result.terminated, baseline.terminated)
                self.assertEqual(target.tokens, control.tokens)
                calls = iter(draft.calls)
                for block in result.blocks:
                    if block.requested_depth:
                        seen, depth, remaining = next(calls)
                        self.assertEqual(seen, prompt + result.emitted[:block.offset])
                        self.assertEqual(depth, block.requested_depth)
                        self.assertEqual(remaining, min(budget, 24-len(prompt))-block.offset)
                self.assertEqual(list(calls), [])

    def test_depth_zero_and_final_slot_never_call_drafter(self):
        d = Draft(random.Random(0))
        for depth, budget in ((0, 5), (5, 1), (5, 0)):
            self.run_model(Target((1, 2)), depth=depth, max_new_tokens=budget, drafter=d)
        self.assertFalse(d.calls)

    def test_eos_and_context_boundaries(self):
        draft = Draft(random.Random(0), exact=True)
        result = self.run_model(Target((10,)), (10,), depth=2, max_new_tokens=5,
                                drafter=draft)
        self.assertTrue(result.terminated)
        self.assertEqual(result.emitted, ())
        self.assertFalse(draft.calls)
        prompt = (0,) * 23
        result = self.run_model(Target(prompt), prompt, depth=5, max_new_tokens=20,
                                drafter=draft)
        self.assertEqual(len(result.emitted), 1)
        self.assertFalse(draft.calls)

    def test_accepted_corrected_and_bonus_eos(self):
        class Scripted(Target):
            def next_logits(self):
                position = self.length - 2
                token = (3, 4, 10)[min(position, 2)]
                return tuple(float(i == token) for i in range(11))

        class FixedDraft:
            def __init__(self, proposal):
                self.proposal = proposal

            def propose(self, prefix, depth, remaining):
                return self.proposal

        for proposal, accepted, rejected in (
            ((3, 4, 10), 3, None), ((3, 4, 9), 2, 2), ((3, 4), 2, None),
        ):
            target = Scripted((1, 2))
            result = self.run_model(target, depth=3, max_new_tokens=5,
                                    drafter=FixedDraft(proposal))
            self.assertEqual(result.emitted, (3, 4, 10))
            self.assertTrue(result.terminated)
            self.assertEqual(target.tokens, [1, 2, 3, 4, 10])
            self.assertEqual(len(result.blocks), 1)
            self.assertEqual(result.blocks[0].verification.accepted_draft_tokens, accepted)
            self.assertEqual(result.blocks[0].verification.rejected_index, rejected)

    def test_drafter_failure_rolls_back_previous_blocks(self):
        target = Target((1, 2))

        class Failing:
            calls = 0

            def propose(self, prefix, depth, remaining):
                self.calls += 1
                if self.calls == 2:
                    raise OSError("draft failure")
                return ()

        with self.assertRaisesRegex(OSError, "draft failure"):
            self.run_model(target, depth=1, max_new_tokens=5, drafter=Failing())
        self.assertEqual(target.tokens, [1, 2])

    def test_partial_target_failure_rolls_back_whole_generation(self):
        class Partial(Target):
            def append(self, tokens):
                if self.length >= 3:
                    self.tokens.append(tokens[0])
                    raise OSError("partial append")
                return super().append(tokens)

        target = Partial((1, 2))
        with self.assertRaisesRegex(OSError, "partial append"):
            self.run_model(target, depth=0, max_new_tokens=5)
        self.assertEqual(target.tokens, [1, 2])

    def test_interrupted_partial_append_restores_prompt(self):
        class Interrupted(Target):
            def append(self, tokens):
                self.tokens.append(tokens[0])
                raise KeyboardInterrupt

        target = Interrupted((1, 2))
        with self.assertRaises(KeyboardInterrupt):
            self.run_model(target, depth=0, max_new_tokens=5)
        self.assertEqual(target.tokens, [1, 2])

    def test_invalid_proposals_and_cache_mismatch(self):
        class TooLong:
            def propose(self, prefix, depth, remaining):
                return (0,) * (depth+1)

        target = Target((1, 2))
        with self.assertRaisesRegex(ValueError, "exceeded"):
            self.run_model(target, depth=1, max_new_tokens=4, drafter=TooLong())
        self.assertEqual(target.tokens, [1, 2])
        with self.assertRaisesRegex(ValueError, "Cache length"):
            self.run_model(Target((1,)), depth=0, max_new_tokens=4)

    def test_rollback_failure_is_explicit(self):
        class Broken(Target):
            def truncate(self, length):
                raise OSError("cannot restore")

        class Failing:
            def propose(self, prefix, depth, remaining):
                raise OSError("draft failure")

        with self.assertRaisesRegex(RuntimeError, "discard backend"):
            self.run_model(Broken((1, 2)), depth=1, max_new_tokens=4, drafter=Failing())

    @unittest.skipUnless(find_spec("torch"), "requires torch")
    def test_synthetic_attention_cache_matches_sequential(self):
        from speculative.attention_cache_cpu import AttentionCache, TinyAttention

        model = TinyAttention(11, 24)
        prompt = (1, 2)
        baseline = AttentionCache(model, prompt)
        target = AttentionCache(model, prompt)
        expected = self.run_model(baseline, depth=0, max_new_tokens=15)
        actual = self.run_model(target, depth=4, max_new_tokens=15,
                                drafter=Draft(random.Random(42)))
        self.assertEqual(actual.emitted, expected.emitted)
        self.assertEqual(actual.terminated, expected.terminated)
        self.assertEqual(target.length, baseline.length)
        for a, b in zip(target.next_logits(), baseline.next_logits()):
            self.assertAlmostEqual(a, b, places=10)


if __name__ == "__main__":
    unittest.main()
