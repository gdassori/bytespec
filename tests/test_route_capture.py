import random
import unittest
from collections import Counter

from speculative.route_capture import capture_selected_routes
from speculative.traffic import account_block

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Optional PyTorch dependency is unavailable")
class RouteCaptureTest(unittest.TestCase):
    def test_actual_cpu_topk_and_rejected_tail(self):
        scores = torch.tensor([[4., 3., 1.], [1., 4., 3.], [3., 1., 4.]])
        ids = scores.topk(2, dim=-1).indices
        routes = capture_selected_routes({2: ids})
        self.assertEqual(routes, {2: ((0, 1), (1, 2), (2, 0))})
        ids.zero_()
        self.assertEqual(routes[2][-1], (2, 0))
        result = account_block(routes, {2: {0: 10, 1: 20, 2: 30}},
                               emitted_tokens=1, accepted_draft_tokens=0,
                               nonexpert_bytes=7, drafter_bytes=3)
        self.assertEqual(result.union_expert_bytes, 60)
        self.assertEqual(result.unshared_expert_bytes, 120)
        self.assertEqual(result.bytes_per_emitted_token, 70)

    def test_noncontiguous_and_layer_local_identity(self):
        ids = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.int16).T
        self.assertFalse(ids.is_contiguous())
        self.assertEqual(capture_selected_routes({4: ids, 9: ids[:, :1]}),
                         {4: ((0, 1), (1, 2), (2, 0)), 9: ((0,), (1,), (2,))})

    def test_invalid_inputs(self):
        valid = torch.tensor([[0], [1]])
        for selected in ({}, {True: valid}, {-1: valid}, {0: [[0]]},
                         {0: valid.float()}, {0: valid.bool()}, {0: valid[0]},
                         {0: valid[:0]}, {0: valid[:, :0]}, {0: valid, 1: valid[:1]},
                         {0: torch.tensor([[-1]])}, {0: torch.tensor([[1, 1]])},
                         {0: torch.empty((2, 1), dtype=torch.long, device="meta")},
                         {0: valid.to_sparse()}):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                capture_selected_routes(selected)

    def test_randomized_accounting_oracle(self):
        rng = random.Random(16217)
        for _ in range(250):
            positions = rng.randint(1, 12)
            rows = {}
            # Different top-k per layer, constant within each tensor.
            for layer in (0, 3):
                k = rng.randint(1, 4)
                rows[layer] = [rng.sample(range(8), k) for _ in range(positions)]
            sizes = {layer: {e: rng.randint(1, 1000) for e in range(8)} for layer in rows}
            routes = capture_selected_routes({layer: torch.tensor(r) for layer, r in rows.items()})
            traffic = account_block(routes, sizes, emitted_tokens=1, accepted_draft_tokens=0,
                                    nonexpert_bytes=0, drafter_bytes=0)
            counts = {layer: Counter(e for row in r for e in row) for layer, r in rows.items()}
            self.assertEqual(traffic.union_expert_bytes,
                             sum(sizes[l][e] for l, c in counts.items() for e in c))
            self.assertEqual(traffic.unshared_expert_bytes,
                             sum(sizes[l][e] * n for l, c in counts.items() for e, n in c.items()))


if __name__ == "__main__":
    unittest.main()
