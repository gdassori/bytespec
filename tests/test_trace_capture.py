"""Greedy capture contract tests, including optional actual CPU execution."""
import hashlib
import importlib.util
import io
import random
import unittest
from dataclasses import replace

from speculative.trace_capture import TraceRequest, capture_manifest, capture_torchscript
from speculative.trace_manifest import load_manifest


SETTINGS = dict(provenance="synthetic", target_revision="fixture-v1",
                tokenizer_sha256="a" * 64, runtime="fake target", vocab_size=10,
                context_limit=8, eos=9)


class CaptureTest(unittest.TestCase):
    def test_prefixes_eos_and_budgets(self):
        requests = [TraceRequest("a", "code", (1,), 6),
                    TraceRequest("b", "math", (4,) * 7, 5),
                    TraceRequest("c", "prose", (1,), 0),
                    TraceRequest("d", "prose", (1,) * 8, 2)]
        calls = []

        def target(prefix):
            calls.append(prefix)
            return 9 if prefix == (1, 2) else 2

        raw = capture_manifest(requests, target, **SETTINGS)
        result = load_manifest(raw)
        self.assertEqual(calls, [(1,), (1, 2), (4,) * 7])
        self.assertEqual([c.continuation for c in result.cases], [(2, 9), (2,), (), ()])
        self.assertEqual([c.max_new_tokens for c in result.cases], [6, 5, 0, 2])
        self.assertEqual(raw, capture_manifest(requests, target, **SETTINGS))

    def test_preflight_validates_all_cases_without_target_calls(self):
        a = TraceRequest("a", "code", (1,), 2)
        for b in [a, replace(a, id="b", prompt=()), replace(a, id="b", prompt=(True,)),
                  replace(a, id="b", max_new_tokens=True), replace(a, id="b", workload="other"),
                  replace(a, id="b", prompt=(1,) * 9)]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                capture_manifest([a, b], lambda _: self.fail("Target invoked"), **SETTINGS)
        with self.assertRaises(ValueError):
            capture_manifest([a], lambda _: self.fail("Target invoked"),
                             **{**SETTINGS, "provenance": "measured"})

    def test_invalid_target_tokens_and_failure(self):
        a = TraceRequest("a", "code", (1,), 2)
        for invalid in [True, -1, 10, 2.0, None]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                capture_manifest([a], lambda _: invalid, **SETTINGS)
        def fail(_):
            raise RuntimeError("target failed")
        with self.assertRaisesRegex(RuntimeError, "target failed"):
            capture_manifest([a], fail, **SETTINGS)

    def test_randomized_reference(self):
        rng = random.Random(161)
        for i in range(500):
            prompt = tuple(rng.randrange(10) for _ in range(rng.randrange(1, 9)))
            limit = rng.randrange(12)
            tokens = [rng.randrange(10) for _ in range(min(limit, 8 - len(prompt)))]
            expected = tokens[:tokens.index(9) + 1] if 9 in tokens else tokens
            calls = []

            def target(prefix):
                calls.append(prefix)
                return tokens[len(prefix) - len(prompt)]

            case = TraceRequest(str(i), "math", prompt, limit)
            actual = load_manifest(capture_manifest([case], target, **SETTINGS)).cases[0]
            self.assertEqual(actual.continuation, tuple(expected))
            self.assertEqual(calls, [prompt + tuple(expected[:j]) for j in range(len(expected))])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
    def test_actual_cpu_logits_and_artifact_hashes(self):
        import torch

        class TinyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weights", torch.tensor([
                    [0., 2., 2., 0.], [0., 0., 0., 3.],
                    [0., 0., 2., 0.], [0., 0., 0., 3.]]))

            def forward(self, ids):
                return torch.nn.functional.one_hot(ids[:, -1], 4).float() @ self.weights

        def save(model):
            buffer = io.BytesIO()
            torch.jit.save(torch.jit.trace(model.eval(), torch.tensor([[0]])), buffer)
            return buffer.getvalue()

        model = save(TinyLM())
        tokenizer = b"synthetic vocabulary: 0 1 2 3"
        args = dict(model_bytes=model, tokenizer_bytes=tokenizer, provenance="synthetic",
                    vocab_size=4, context_limit=8, eos=3)
        requests = [TraceRequest("a", "code", (0,), 5), TraceRequest("b", "math", (2,), 2)]
        raw = capture_torchscript(requests, **args)
        actual = load_manifest(raw)
        self.assertEqual([c.continuation for c in actual.cases], [(1, 3), (2, 2)])
        self.assertEqual(actual.target_revision, "torchscript-sha256:" + hashlib.sha256(model).hexdigest())
        self.assertEqual(actual.tokenizer_sha256, hashlib.sha256(tokenizer).hexdigest())
        self.assertIn("CPU", actual.runtime)
        self.assertEqual(raw, capture_torchscript(requests, **args))
        with self.assertRaises(ValueError):
            capture_torchscript(requests, **{**args, "vocab_size": 5})
        bad = TinyLM()
        bad.weights[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            capture_torchscript(requests, **{**args, "model_bytes": save(bad)})


if __name__ == "__main__":
    unittest.main()
