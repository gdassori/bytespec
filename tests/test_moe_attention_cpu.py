"""Real CPU tensor tests with synthetic weights, not hardware benchmarks."""
import importlib.util
import random
import unittest
from dataclasses import replace
from unittest.mock import patch

from speculative.moe_attention_cpu import MoEAttentionCache, TinyMoEAttention


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class MoEAttentionTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.model = TinyMoEAttention(13, 64)

    def predict(self, prefix):
        return self.model.full_logits(prefix)[-1].argmax().item()

    def assert_accounting(self, trace):
        sizes = self.model.expert_sizes()
        union = unshared = 0
        for p in trace.passes:
            flat = [expert for row in p.routes for expert in row]
            self.assertTrue(all(len(set(row)) == self.model.top_k
                                for row in p.routes))
            self.assertEqual(p.traffic.routed_positions, len(p.routes))
            self.assertEqual(p.traffic.assignments, len(flat))
            self.assertEqual(p.traffic.unique_experts, len(set(flat)))
            union += sum(sizes[e] for e in set(flat))
            unshared += sum(sizes[e] for e in flat)
        self.assertEqual(trace.union_expert_bytes, union)
        self.assertEqual(trace.unshared_expert_bytes, unshared)
        emitted = len(trace.result.emitted)
        self.assertEqual(trace.expert_bytes_per_emitted_token,
                         union / emitted if emitted else None)

        if not emitted:
            with self.assertRaises(ValueError):
                trace.modeled_traffic()
            return
        self.assertEqual(dict(trace.expert_sizes), sizes)
        report = trace.modeled_traffic(nonexpert_bytes=11, drafter_bytes=7)
        pooled = {e for p in trace.passes for row in p.routes for e in row}
        self.assertEqual(report.cold_pass_expert_bytes, union)
        self.assertEqual(report.pooled.union_expert_bytes,
                         sum(sizes[e] for e in pooled))
        self.assertEqual(report.pooled.unshared_expert_bytes, unshared)
        self.assertEqual(report.cold_pass_modeled_bytes, union + 18)
        self.assertEqual(report.cold_pass_bytes_per_emitted_token,
                         (union + 18) / emitted)
        self.assertEqual(report.pooled.emitted_tokens, emitted)
        self.assertEqual(report.pooled.accepted_draft_tokens,
                         trace.result.accepted_draft_tokens)

    def test_grouped_dispatch_matches_scalar_experts_and_ties(self):
        torch = self.torch
        hidden = torch.randn(8, self.model.width,
                             generator=torch.Generator().manual_seed(7),
                             dtype=torch.float64)
        # Exact ties must choose lower expert IDs, even at the cutoff.
        hidden[0].zero_()
        actual, selected = self.model._routed_readout(hidden)
        expected = []
        routes = []
        for row in hidden:
            scores = row @ self.model._router
            ids = sorted(range(len(scores)), key=lambda e: (-float(scores[e]), e))
            ids = ids[:self.model.top_k]
            routes.append(ids)
            gates = scores[ids].softmax(0)
            mixed = sum(gate * ((row @ self.model._up[e]).relu()
                                @ self.model._down[e])
                        for e, gate in zip(ids, gates, strict=True))
            expected.append((row + mixed) @ self.model._out)
        self.assertEqual(selected.tolist(), routes)
        self.assertEqual(routes[0], [0, 1])
        torch.testing.assert_close(actual, torch.stack(expected),
                                   rtol=1e-10, atol=1e-12)

    def test_rejected_tail_and_correction_are_separate_cold_passes(self):
        prefix = (2, 4)
        first = self.predict(prefix)
        second = self.predict(prefix + (first,))
        wrong = (second + 1) % 13
        eos = next(t for t in range(13) if t not in (first, second, wrong))
        draft = (first, wrong, wrong)
        cache = MoEAttentionCache(self.model, prefix)
        trace = cache.verify_with_traffic(draft, remaining=5, eos=eos)
        self.assertEqual(trace.result.emitted, (first, second))
        self.assertEqual(trace.result.accepted_draft_tokens, 1)
        self.assertEqual(trace.result.rejected_index, 1)
        self.assertEqual([len(p.routes) for p in trace.passes], [3, 1])
        self.assert_accounting(trace)
        corrupted = replace(trace, expert_sizes=tuple(
            (e, size * 2) for e, size in trace.expert_sizes))
        with self.assertRaisesRegex(ValueError, "disagree"):
            corrupted.modeled_traffic()
        # Independent full-prefix causal route reconstruction.
        for tokens, p in ((prefix + draft, trace.passes[0]),
                          (prefix + (first, second), trace.passes[1])):
            x, q, k, v = self.model._project(tokens, 0)
            scores = q @ k.T / self.model.width ** 0.5
            mask = self.torch.ones_like(scores, dtype=self.torch.bool).triu(1)
            hidden = x + scores.masked_fill(mask, float("-inf")).softmax(-1) @ v
            ids = (hidden @ self.model._router).argsort(
                dim=-1, descending=True, stable=True)[:, :self.model.top_k]
            self.assertEqual(p.routes,
                             tuple(tuple(r) for r in ids[-len(p.routes):].tolist()))
        self.assertEqual(cache.length, len(prefix) + 2)
        self.torch.testing.assert_close(
            self.torch.tensor(cache.next_logits(), dtype=self.torch.float64),
            self.model.full_logits(prefix + (first, second))[-1],
            rtol=1e-10, atol=1e-12)

    def test_bonus_eos_clipping_and_no_work(self):
        prefix = (2, 4)
        first = self.predict(prefix)
        bonus = self.predict(prefix + (first,))
        eos = next(t for t in range(13) if t not in (first, bonus))
        cache = MoEAttentionCache(self.model, prefix)
        trace = cache.verify_with_traffic((first, first, first), remaining=2, eos=eos)
        self.assertEqual(trace.result.emitted, (first, bonus))
        self.assertEqual([len(p.routes) for p in trace.passes], [1, 1])
        self.assert_accounting(trace)
        trace = cache.verify_with_traffic((), remaining=0, eos=eos)
        self.assertEqual(trace.passes, ())
        self.assert_accounting(trace)
        trace = cache.verify_with_traffic((), remaining=1, eos=eos)
        self.assertEqual([len(p.routes) for p in trace.passes], [1])
        self.assert_accounting(trace)
        cache = MoEAttentionCache(self.model, prefix)
        trace = cache.verify_with_traffic((first,), remaining=2, eos=first)
        self.assertTrue(trace.result.terminated)
        self.assertEqual(trace.result.emitted, (first,))
        self.assertEqual([len(p.routes) for p in trace.passes], [1])
        self.assert_accounting(trace)

    def test_failure_does_not_leak_trace_into_next_call(self):
        prefix = (2, 4)
        first = self.predict(prefix)
        wrong = (first + 1) % 13
        eos = next(t for t in range(13) if t not in (first, wrong))
        cache = MoEAttentionCache(self.model, prefix)
        original = self.model._routed_readout
        calls = 0

        def fail_correction(hidden):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("Injected correction failure")
            return original(hidden)

        with patch.object(self.model, "_routed_readout", side_effect=fail_correction):
            with self.assertRaisesRegex(RuntimeError, "Injected correction"):
                cache.verify_with_traffic((wrong,), remaining=3, eos=eos)
        self.assertEqual(cache.length, len(prefix))
        trace = cache.verify_with_traffic((), remaining=1, eos=eos)
        self.assertEqual(trace.result.emitted, (first,))
        self.assertEqual(len(trace.passes), 1)
        self.assert_accounting(trace)

    def test_seeded_generations_match_autoregressive_oracle(self):
        rng = random.Random(162)
        eos = 12
        accepted = rejected = 0
        for _ in range(80):
            prompt = [rng.randrange(eos) for _ in range(rng.randrange(1, 6))]
            budget = rng.randrange(1, 18)
            oracle = prompt.copy()
            for _ in range(budget):
                token = self.predict(oracle)
                oracle.append(token)
                if token == eos:
                    break
            committed = prompt.copy()
            cache = MoEAttentionCache(self.model, prompt)
            remaining = budget
            while remaining:
                draft = []
                speculative = committed.copy()
                for _ in range(rng.randrange(1, 6)):
                    token = (self.predict(speculative) if rng.random() < 0.7
                             else rng.randrange(13))
                    draft.append(token)
                    speculative.append(token)
                    if token == eos:
                        break
                trace = cache.verify_with_traffic(draft, remaining=remaining, eos=eos)
                self.assert_accounting(trace)
                result = trace.result
                accepted += result.accepted_draft_tokens
                rejected += result.rejected_index is not None
                committed.extend(result.emitted)
                remaining -= len(result.emitted)
                self.assertEqual(cache.length, len(committed))
                if result.terminated:
                    break
            self.assertEqual(committed, oracle)
        self.assertGreater(accepted, 0)
        self.assertGreater(rejected, 0)


if __name__ == "__main__":
    unittest.main()
