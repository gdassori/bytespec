import random
import unittest
from collections import Counter

from speculative.pass_traffic import (
    account_verification_passes, aggregate_cold_pass_bytes_per_emitted,
)
from speculative.traffic import account_block


def account(passes, sizes, *, emitted=1, accepted=0, other=0, draft=0):
    return account_verification_passes(
        passes, sizes, emitted_tokens=emitted, accepted_draft_tokens=accepted,
        nonexpert_bytes=other, drafter_bytes=draft,
    )


class PassTrafficTest(unittest.TestCase):
    def test_rejected_tail_and_correction_are_both_charged(self):
        sizes = {0: {0: 10, 1: 20, 2: 30}, 4: {0: 100, 1: 200}}
        result = account(
            [{0: [[0], [1], [2]], 4: [[0], [0], [1]]},
             {0: [[1]], 4: [[0]]}], sizes, other=5, draft=7,
        )
        self.assertEqual(result.cold_pass_expert_bytes, 480)
        self.assertEqual(result.pooled.union_expert_bytes, 360)
        self.assertEqual(result.pooled.unshared_expert_bytes, 580)
        self.assertEqual(result.cold_pass_modeled_bytes, 492)
        self.assertEqual(result.cold_pass_bytes_per_emitted_token, 492)
        self.assertIsNone(result.cold_pass_bytes_per_accepted_token)
        self.assertEqual([p[0].routed_positions for p in result.passes], [3, 1])

    def test_single_pass_matches_block_and_snapshot(self):
        routes = {0: [[0], [1], [0]]}
        sizes = {0: {0: 10, 1: 20}}
        result = account([routes], sizes, emitted=3, accepted=2, other=8, draft=4)
        expected = account_block(routes, sizes, emitted_tokens=3,
                                 accepted_draft_tokens=2, nonexpert_bytes=8,
                                 drafter_bytes=4)
        self.assertEqual(result.pooled, expected)
        self.assertEqual(result.cold_pass_modeled_bytes, expected.modeled_bytes)
        self.assertEqual(result.cold_pass_bytes_per_accepted_token, 21)
        routes[0][0][0] = 1
        sizes[0][0] = 100
        self.assertEqual(result.cold_pass_modeled_bytes, 42)

    def test_token_weighted_aggregation(self):
        sizes = {0: {0: 100}}
        a = account([{0: [[0]]}, {0: [[0]]}], sizes)
        b = account([{0: [[0]] * 3}], sizes, emitted=3, accepted=2)
        self.assertEqual(aggregate_cold_pass_bytes_per_emitted([a, b]), 75)
        with self.assertRaises(ValueError):
            aggregate_cold_pass_bytes_per_emitted([])

    def test_invalid_passes_cannot_cancel_out(self):
        sizes = {0: {0: 10}, 1: {0: 20}}
        for passes in ([], [{}], [{0: [[0]]}],
                       [{0: [[0]], 1: [[0], [0]]}, {0: [[0], [0]], 1: [[0]]}],
                       [{0: [[0, 0]], 1: [[0]]}], [{0: [[0]], 1: [[1]]}]):
            with self.subTest(passes=passes), self.assertRaises(ValueError):
                account(passes, sizes)
        for kwargs in ({"emitted": 0}, {"accepted": 2}, {"other": -1}, {"draft": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                account([{0: [[0]], 1: [[0]]}], sizes, **kwargs)

    def test_seeded_multi_layer_oracle(self):
        rng = random.Random(162)
        for _ in range(300):
            sizes = {layer: {e: rng.randint(1, 1000) for e in range(8)}
                     for layer in (0, 3, 7)}
            passes = []
            for _ in range(rng.randint(1, 5)):
                positions = rng.randint(1, 6)
                passes.append({layer: [rng.sample(range(8), 3) for _ in range(positions)]
                               for layer in sizes})
            result = account(passes, sizes)
            cold = pooled = unshared = 0
            for layer, weights in sizes.items():
                total = Counter()
                for routes in passes:
                    counts = Counter(e for row in routes[layer] for e in row)
                    total.update(counts)
                    cold += sum(weights[e] for e in counts)
                pooled += sum(weights[e] for e in total)
                unshared += sum(weights[e] * n for e, n in total.items())
            self.assertEqual(result.cold_pass_expert_bytes, cold)
            self.assertEqual(result.pooled.union_expert_bytes, pooled)
            self.assertEqual(result.pooled.unshared_expert_bytes, unshared)
            self.assertLessEqual(pooled, cold)
            self.assertLessEqual(cold, unshared)


if __name__ == "__main__":
    unittest.main()
