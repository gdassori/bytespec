import random
import unittest

from speculative.batched_cpu import verify_torch_block

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Optional PyTorch CPU control")
class BatchedCPUTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        # Dense causal control: cumulative embeddings followed by a fixed projection.
        self.embedding = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        self.weight = torch.tensor([[1., 0., -1., 0.], [0., 1., 0., -1.]])

    def model(self, ids):
        self.calls.append(tuple(ids[0].tolist()))
        return self.embedding[ids].cumsum(dim=1) @ self.weight

    def step(self, prefix, draft, remaining=8, context=16, eos=3):
        return verify_torch_block(self.model, prefix, draft, vocab_size=4,
                                  context_limit=context, remaining=remaining, eos=eos)

    def sequential(self, prefix, budget):
        emitted = []
        for _ in range(budget):
            token = int(self.model(torch.tensor([prefix + tuple(emitted)]))[0, -1].argmax())
            emitted.append(token)
            if token == 3:
                break
        return tuple(emitted)

    def test_randomized_committed_prefix_matches_sequential(self):
        rng = random.Random(156)
        for _ in range(250):
            prompt = tuple(rng.randrange(4) for _ in range(rng.randrange(1, 5)))
            budget = rng.randrange(1, 9)
            expected = self.sequential(prompt, budget)
            committed = ()
            while len(committed) < budget:
                k = rng.randrange(6)
                draft = tuple(rng.randrange(3) for _ in range(k))
                before = len(self.calls)
                result = self.step(prompt + committed, draft, budget - len(committed))
                self.assertEqual(len(self.calls), before + 1)
                self.assertEqual(self.calls[-1][:len(prompt + committed)], prompt + committed)
                committed += result.emitted
                if result.terminated:
                    break
            self.assertEqual(committed, expected)

    def test_rejection_discards_suffix_and_next_call_uses_correction(self):
        result = self.step((0,), (0, 1, 2))
        self.assertEqual((result.emitted, result.accepted_draft_tokens, result.rejected_index),
                         ((0, 0), 1, 1))
        self.step((0,) + result.emitted, ())
        self.assertEqual(self.calls, [(0, 0, 1, 2), (0, 0, 0)])

    def test_bonus_eos_ties_and_budget(self):
        self.assertEqual(self.step((0,), (0, 0)).emitted, (0, 0, 0))
        self.assertEqual(self.step((0, 2), ()).emitted, (0,))
        self.assertTrue(self.step((3,), (3,)).terminated)
        self.assertEqual(self.step((3,), (3,)).emitted, (3,))
        self.assertEqual(self.step((0,), (1, 2), remaining=1).emitted, (0,))
        self.assertEqual(self.step((0,), (0, 0), context=2).emitted, (0,))
        before = len(self.calls)
        self.assertEqual(self.step((0,), (), context=1).emitted, ())
        self.assertEqual(self.step((0,), (), remaining=0).emitted, ())
        self.assertEqual(len(self.calls), before)

    def test_invalid_contract(self):
        for prompt, draft in (((), ()), ((0,), (3, 0)), ((True,), ()), ((0,), (4,))):
            with self.assertRaises(ValueError):
                self.step(prompt, draft)
        for output in (torch.zeros(1, 4), torch.zeros(1, 1, 4, dtype=torch.int64),
                       torch.full((1, 1, 4), float("nan"))):
            with self.assertRaises(ValueError):
                verify_torch_block(lambda _: output, (0,), (), vocab_size=4,
                                   context_limit=4, remaining=1, eos=3)
