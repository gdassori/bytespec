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
        self.assertEqual(result.checked_rows, 10)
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
