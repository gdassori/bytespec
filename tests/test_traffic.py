import random
import unittest
from collections import Counter

from speculative.traffic import account_block, aggregate_bytes_per_emitted


def block(routes, sizes, emitted=1, accepted=0, other=0, draft=0):
    return account_block(routes, sizes, emitted_tokens=emitted,
                         accepted_draft_tokens=accepted,
                         nonexpert_bytes=other, drafter_bytes=draft)


class TrafficTest(unittest.TestCase):
    def test_overlap_and_layer_identity(self):
        b = block({0: [[0, 1], [1, 2]], 4: [[0], [0]]},
                  {0: {0: 10, 1: 20, 2: 30}, 4: {0: 100}},
                  emitted=2, accepted=1, other=30, draft=10)
        self.assertEqual(b.unshared_expert_bytes, 280)
        self.assertEqual(b.union_expert_bytes, 160)
        self.assertEqual(b.modeled_bytes, 200)
        self.assertEqual(b.bytes_per_emitted_token, 100)
        self.assertEqual(b.bytes_per_accepted_token, 200)
        self.assertEqual([x.unique_experts for x in b.layers], [3, 1])

    def test_rejected_tail_is_charged(self):
        b = block({0: [[0], [1], [2]]}, {0: {0: 10, 1: 20, 2: 30}})
        self.assertEqual(b.bytes_per_emitted_token, 60)
        self.assertIsNone(b.bytes_per_accepted_token)

    def test_weighted_aggregation(self):
        a = block({0: [[0]]}, {0: {0: 100}})
        b = block({0: [[0]] * 3}, {0: {0: 100}}, emitted=4, accepted=3)
        self.assertEqual(aggregate_bytes_per_emitted([a, b]), 40)
        with self.assertRaises(ValueError):
            aggregate_bytes_per_emitted([])

    def test_invalid_inputs(self):
        cases = [({}, {}), ({0: [[0]]}, {1: {0: 1}}),
                 ({0: []}, {0: {0: 1}}), ({0: [[]]}, {0: {0: 1}}),
                 ({0: [[0, 0]]}, {0: {0: 1}}), ({0: [[1]]}, {0: {0: 1}}),
                 ({0: [[True]]}, {0: {1: 1}}), ({0: [[0]]}, {0: {0: 0}}),
                 ({0: [[0]], 1: [[0], [0]]}, {0: {0: 1}, 1: {0: 1}})]
        for routes, sizes in cases:
            with self.subTest(routes=routes, sizes=sizes), self.assertRaises(ValueError):
                block(routes, sizes)
        for kwargs in ({"emitted": 0}, {"accepted": 2}, {"other": -1}, {"draft": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                block({0: [[0]]}, {0: {0: 1}}, **kwargs)

    def test_randomized_against_counter(self):
        rng = random.Random(162)
        for _ in range(500):
            sizes = {e: rng.randint(1, 1000) for e in range(16)}
            rows = [rng.sample(range(16), 3) for _ in range(rng.randint(1, 12))]
            counts = Counter(e for row in rows for e in row)
            b = block({0: rows}, {0: sizes})
            self.assertEqual(b.union_expert_bytes, sum(sizes[e] for e in counts))
            self.assertEqual(b.unshared_expert_bytes, sum(sizes[e] * n for e, n in counts.items()))
            self.assertLessEqual(b.union_expert_bytes, b.unshared_expert_bytes)


if __name__ == "__main__":
    unittest.main()
