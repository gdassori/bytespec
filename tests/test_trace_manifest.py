"""CPU-only manifest contract and integrity tests."""
import hashlib
import json
import random
import unittest
from dataclasses import replace

from speculative.depth import Forecast
from speculative.exploration import ExplorationController
from speculative.prompt_lookup import PromptLookupDrafter
from speculative.replay import replay
from speculative.trace_manifest import load_manifest


def manifest():
    return dict(version=1, provenance="synthetic", target_revision="fixture-v1",
                tokenizer_sha256="a" * 64, runtime="fixture generator v1", vocab_size=10,
                context_limit=8, eos=9, cases=[dict(id="a", workload="code",
                prompt=[1], continuation=[2, 9], max_new_tokens=6)])


def encode(obj):
    return json.dumps(obj).encode("utf-8")


class TraceManifestTest(unittest.TestCase):
    def test_exact_hash_and_immutable_inputs(self):
        raw = encode(manifest())
        loaded = load_manifest(raw)
        self.assertEqual(loaded.source_sha256, hashlib.sha256(raw).hexdigest())
        self.assertNotEqual(loaded.source_sha256, load_manifest(raw + b"\n").source_sha256)
        self.assertEqual(loaded.provenance, "synthetic")
        case = loaded.cases[0]
        self.assertEqual(loaded.replay_kwargs(case), dict(prompt=(1,), continuation=(2, 9),
                         max_new_tokens=6, vocab_size=10, context_limit=8, eos=9))
        with self.assertRaises(ValueError):
            loaded.replay_kwargs(replace(case, id="foreign"))

    def test_schema_and_provenance(self):
        for field, value in [("version", True), ("version", 2), ("provenance", "measured"),
                             ("tokenizer_sha256", "A" * 64), ("runtime", " "),
                             ("target_revision", ""), ("vocab_size", True), ("eos", 10),
                             ("context_limit", 1), ("cases", []), ("extra", 0)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_manifest(encode({**manifest(), field: value}))
        with self.assertRaises(ValueError):
            load_manifest(b'{"version":1,"version":1}')
        raw = encode(manifest()).replace(b'"id": "a"', b'"id": "a", "id": "b"')
        with self.assertRaises(ValueError):
            load_manifest(raw)

    def test_case_validation(self):
        for change in [dict(prompt=[]), dict(prompt=[True]), dict(continuation=[9, 2]),
                       dict(continuation=[10]), dict(continuation=[2]),
                       dict(continuation=[2, 9], max_new_tokens=1),
                       dict(max_new_tokens=True), dict(workload="other"), dict(id="")]:
            obj = manifest()
            obj["cases"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_manifest(encode(obj))
        obj = manifest()
        obj["cases"] *= 2
        with self.assertRaises(ValueError):
            load_manifest(encode(obj))

    def test_context_and_generation_boundaries(self):
        for prompt, truth, limit in [([1] * 8, [], 10), ([1], [], 0),
                                     ([1] * 6, [2, 3], 10), ([1], [2, 3], 2)]:
            obj = manifest()
            obj["cases"][0].update(prompt=prompt, continuation=truth, max_new_tokens=limit)
            self.assertEqual(load_manifest(encode(obj)).cases[0].continuation, tuple(truth))
        obj = manifest()
        obj["cases"][0].update(prompt=[1] * 9, continuation=[], max_new_tokens=0)
        with self.assertRaises(ValueError):
            load_manifest(encode(obj))

    def test_matched_replay_for_all_workloads(self):
        obj = manifest()
        obj["context_limit"] = 16
        obj["cases"] = [dict(id=workload, workload=workload, prompt=[1, 2, 1],
                             continuation=truth, max_new_tokens=10)
                        for workload, truth in [("code", [2, 1, 2, 9]),
                                                ("math", [8, 7, 9]),
                                                ("prose", [2, 9])]]
        loaded = load_manifest(encode(obj))
        priors = [Forecast((0.99,) * k, 0, 100 + 15 * k, 0, 0, 100, 100, 100)
                  for k in range(3)]
        for case in loaded.cases:
            kwargs = loaded.replay_kwargs(case)
            def drafter():
                return PromptLookupDrafter(vocab_size=loaded.vocab_size,
                                           context_limit=loaded.context_limit, eos=loaded.eos)
            baseline = replay(**kwargs, forecasts=priors)
            fixed = replay(**kwargs, depth=2, drafter=drafter(), forecasts=priors)
            adaptive = replay(**kwargs, drafter=drafter(), forecasts=priors,
                              controller=ExplorationController(interval=None))
            self.assertEqual(baseline.emitted, case.continuation)
            self.assertEqual(fixed.emitted, baseline.emitted)
            self.assertEqual(adaptive.emitted, baseline.emitted)
            self.assertEqual(baseline.summary()["modeled_logical_bytes"],
                             100 * len(case.continuation))

    def test_randomized_complete_and_truncated_traces(self):
        rng = random.Random(161)
        for _ in range(500):
            obj = manifest()
            size = rng.randrange(1, 8)
            limit = rng.randrange(1, 15)
            budget = min(limit, 8 - size)
            truth = [rng.randrange(9) for _ in range(budget)]
            obj["cases"][0].update(prompt=[1] * size, continuation=truth,
                                   max_new_tokens=limit)
            self.assertEqual(load_manifest(encode(obj)).cases[0].continuation, tuple(truth))
            obj["cases"][0]["continuation"] = truth[:-1]
            with self.assertRaises(ValueError):
                load_manifest(encode(obj))
            obj["cases"][0]["continuation"] = truth[:-1] + [9]
            load_manifest(encode(obj))


if __name__ == "__main__":
    unittest.main()
