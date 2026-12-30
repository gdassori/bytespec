import unittest

from speculative.prefix_parity import audit_prefix_parity


class Target:
    def __init__(self, prefix, *, leaky=False, corrupt_rollback=False):
        self.prefix = tuple(prefix)
        self.leaky = leaky
        self.corrupt_rollback = corrupt_rollback
        self.rolled_back = False

    @property
    def length(self):
        return len(self.prefix)

    @staticmethod
    def logits(prefix):
        return tuple(float((sum(prefix) + i) % 7) for i in range(7))

    def next_logits(self):
        row = self.logits(self.prefix)
        if self.rolled_back and self.corrupt_rollback:
            return tuple(x + 1 for x in row)
        return row

    def append(self, tokens):
        start = self.length
        self.prefix += tuple(tokens)
        return tuple(self.logits(self.prefix if self.leaky else self.prefix[:i])
                     for i in range(start + 1, self.length + 1))

    def truncate(self, length):
        self.prefix = self.prefix[:length]
        self.rolled_back = True


class PrefixParityTests(unittest.TestCase):
    def audit(self, factory=Target, **kwargs):
        return audit_prefix_parity(factory, (1, 2), (3, 4, 1),
                                   vocab_size=7, context_limit=5, **kwargs)

    def test_exact_parity(self):
        result = self.audit()
        self.assertTrue(result.passed)
        self.assertEqual(result.checked_rows, 30)
        self.assertEqual(result.max_abs_error, 0.0)

    def test_future_leak(self):
        result = self.audit(lambda p: Target(p, leaky=True))
        self.assertFalse(result.passed)
        self.assertFalse(result.greedy_agreement)
        self.assertFalse(result.numerical_agreement)

    def test_rollback_corruption(self):
        result = self.audit(lambda p: Target(p, corrupt_rollback=True))
        self.assertFalse(result.numerical_agreement)
        self.assertTrue(result.greedy_agreement)
        self.assertEqual(result.max_abs_error, 1.0)

    def test_greedy_mismatch_inside_tolerance(self):
        result = self.audit(lambda p: Target(p, leaky=True), atol=10.0)
        self.assertTrue(result.numerical_agreement)
        self.assertFalse(result.greedy_agreement)
        self.assertFalse(result.passed)

    def test_invalid_input_never_calls_factory(self):
        def factory(_):
            self.fail("Invalid input reached factory")
        for kwargs in ({"atol": float("nan")}, {"rtol": -1},
                       {"atol": True}, {"atol": 10**400}):
            with self.assertRaises(ValueError):
                self.audit(factory, **kwargs)
        with self.assertRaises(ValueError):
            audit_prefix_parity(factory, (1,), (True,), vocab_size=7,
                                context_limit=5)

    def test_stale_cache_after_rollback(self):
        class Stale(Target):
            def append(self, tokens):
                rows = super().append(tokens)
                if self.rolled_back:
                    return tuple(tuple(x + 1 for x in row) for row in rows)
                return rows
        self.assertFalse(self.audit(Stale).passed)

    def test_direct_multi_token_rollback(self):
        class SingleStepOnly(Target):
            def truncate(self, length):
                self.corrupt_rollback = self.length - length > 1
                super().truncate(length)

        self.assertFalse(self.audit(SingleStepOnly).passed)

    def test_correction_after_nonempty_retained_block(self):
        class PartialRollback(Target):
            def append(self, tokens):
                stale = self.rolled_back and self.length > 2
                rows = super().append(tokens)
                if stale:
                    return tuple(tuple(x + 1 for x in row) for row in rows)
                return rows

        self.assertFalse(self.audit(PartialRollback).passed)

    def test_each_rollback_gets_a_distinct_continuation(self):
        traces = []

        class Trace(Target):
            def truncate(self, length):
                self.trace = [self.prefix, length]
                traces.append(self.trace)
                super().truncate(length)

            def append(self, tokens):
                if self.rolled_back:
                    self.trace.append(tokens)
                return super().append(tokens)

        self.assertTrue(self.audit(Trace).passed)
        self.assertEqual(len(traces), 3)
        for retained, (block, length, correction) in enumerate(sorted(traces)):
            self.assertEqual(block, (1, 2, 3, 4, 1))
            self.assertEqual(length, 2 + retained)
            self.assertEqual(len(correction), 1)
            self.assertNotEqual(correction[0], block[length])

    def test_no_distinct_correction_for_singleton_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "distinct correction"):
            audit_prefix_parity(lambda _: self.fail("Invalid vocabulary reached factory"),
                                (0,), (0,), vocab_size=1, context_limit=2)

    def test_drift_must_be_checked_against_fresh_after_each_append(self):
        for after_correction in (False, True):
            class Drift(Target):
                drift = 0.0

                def append(self, tokens):
                    rows = super().append(tokens)
                    if self.rolled_back == after_correction:
                        self.drift = 0.18
                        return tuple(tuple(x + 0.09 for x in row) for row in rows)
                    return rows

                def next_logits(self):
                    return tuple(x + self.drift for x in super().next_logits())

                def truncate(self, length):
                    super().truncate(length)
                    self.drift = 0.0

            with self.subTest(after_correction=after_correction):
                result = self.audit(Drift, atol=0.1)
                self.assertTrue(result.greedy_agreement)
                self.assertFalse(result.numerical_agreement)
                self.assertAlmostEqual(result.max_abs_error, 0.18)

    def test_logits_read_must_preserve_cache_length(self):
        class MutatingRead(Target):
            def next_logits(self):
                row = super().next_logits()
                self.prefix += (0,)
                return row

        with self.assertRaisesRegex(ValueError, "length"):
            self.audit(MutatingRead)

    def test_bad_rows_fail_closed(self):
        class Nonfinite(Target):
            def append(self, tokens):
                super().append(tokens)
                return ((float("inf"),) * 7,) * len(tokens)
        with self.assertRaisesRegex(ValueError, "Non-finite|non-finite"):
            self.audit(Nonfinite)

        class Missing(Target):
            def append(self, tokens):
                super().append(tokens)
                return ()
        with self.assertRaisesRegex(ValueError, "wrong number"):
            self.audit(Missing)


if __name__ == "__main__":
    unittest.main()
