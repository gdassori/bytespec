"""External drafter report tests; synthetic traces and an optional CPU toy model."""
import importlib.util
import json
import unittest
from unittest.mock import Mock

from speculative.prompt_lookup import PromptLookupDrafter
from speculative.replay_report import compare_drafter, compare_prompt_lookup
from test_replay_report import PRIORS, case, encode


IDENTITY = dict(drafter_revision="toy-v1", drafter_runtime="deterministic fake",
                drafter_tokenizer_sha256="a" * 64)


class ExternalReplayReportTest(unittest.TestCase):
    def run_report(self, raw, factory, **overrides):
        options = dict(IDENTITY, fixed_depths=[1, 2], interval=None)
        options.update(overrides)
        return compare_drafter(raw, PRIORS, drafter_factory=factory, **options)

    def test_prompt_lookup_parity(self):
        raw = encode([case("a", "code", [1, 2, 1], [2, 1, 2, 9], 10),
                      case("b", "math", [1], [8, 7, 9], 10),
                      case("c", "prose", [1], [], 0)])
        factory = Mock(side_effect=lambda: PromptLookupDrafter(
            vocab_size=10, context_limit=64, eos=9))
        external = self.run_report(raw, factory)
        self.assertEqual(factory.call_count, 9)
        self.assertTrue(all(not call.args and not call.kwargs for call in factory.call_args_list))
        self.assertEqual(external.pop("drafter"), {
            "kind": "external", "revision": "toy-v1", "runtime": "deterministic fake",
            "tokenizer_sha256": "a" * 64})
        internal = compare_prompt_lookup(raw, PRIORS, fixed_depths=[1, 2], interval=None)
        self.assertEqual(internal.pop("drafter"), {"kind": "prompt_lookup", "max_ngram": 4})
        self.assertEqual(external, internal)
        self.assertEqual(json.loads(json.dumps(external, allow_nan=False)), external)

    def test_state_isolation_and_committed_prefix(self):
        instances = []

        class Stateful:
            def __init__(self):
                self.calls = []
                instances.append(self)

            def propose(self, prefix, depth, remaining):
                self.calls.append((prefix, depth, remaining))
                return (2 if len(self.calls) == 1 else 8,) * depth

        cases = [case("a", "code", [1], [2, 2, 2, 8, 9], 12),
                 case("b", "math", [3], [2, 2, 8, 9], 12)]
        first = self.run_report(encode(cases), Stateful)
        self.assertEqual(len(instances), 6)
        for item, source in zip(instances, [cases[0]] * 3 + [cases[1]] * 3, strict=True):
            self.assertTrue(item.calls)
            self.assertEqual(item.calls[0][0], tuple(source["prompt"]))
            for prefix, depth, remaining in item.calls:
                offset = len(prefix) - len(source["prompt"])
                self.assertEqual(prefix, tuple(source["prompt"] + source["continuation"][:offset]))
                self.assertEqual(remaining, 12 - offset)
                self.assertLess(depth, remaining)
        second = self.run_report(encode(cases[::-1]), Stateful)
        self.assertEqual(first["overall"], second["overall"])
        self.assertEqual(first["by_workload"], second["by_workload"])

    def test_preflight_and_invalid_proposals(self):
        raw = encode([case("a", "code", [1], [2, 3, 9], 12)])
        factory = Mock()
        for settings in ({"drafter_tokenizer_sha256": "b" * 64}, {"drafter_revision": " "},
                         {"drafter_runtime": " cpu "}, {"interval": 1}, {"fixed_depths": [3]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.run_report(raw, factory, **settings)
        factory.assert_not_called()
        for invalid in (None, object()):
            with self.assertRaises(TypeError):
                self.run_report(raw, lambda: invalid)
        invalid = Mock()
        invalid.propose.return_value = (False,)
        with self.assertRaises(ValueError):
            self.run_report(raw, lambda: invalid)
        failing = Mock()
        failing.propose.side_effect = RuntimeError("device failed")
        with self.assertRaisesRegex(RuntimeError, "device failed"):
            self.run_report(raw, lambda: failing)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch CPU control")
    def test_cpu_tensor_drafter(self):
        import torch

        weights = torch.zeros((10, 10), device="cpu")
        for src, dst in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 9), (8, 9)):
            weights[src, dst] = 1

        class Tiny:
            def propose(self, prefix, depth, remaining):
                tokens = []
                current = prefix[-1]
                with torch.inference_mode():
                    for _ in range(depth):
                        logits = torch.nn.functional.one_hot(torch.tensor(current), 10).float() @ weights
                        current = int(logits.argmax())
                        tokens.append(current)
                        if current == 9:
                            break
                return tuple(tokens)

        raw = encode([case("good", "code", [1], [2, 3, 4, 5, 9], 12),
                      case("bad", "math", [1], [8, 9], 12)])
        result = self.run_report(raw, Tiny, drafter_runtime=f"PyTorch {torch.__version__} CPU toy")
        rows = {(row["case_id"], row["policy"]): row for row in result["cases"]}
        good = rows[("good", "fixed_2")]
        bad = rows[("bad", "fixed_2")]
        self.assertEqual((good["emitted_tokens"], good["accepted_tokens"], good["verification_blocks"]),
                         (5, 4, 2))
        self.assertEqual((bad["emitted_tokens"], bad["accepted_tokens"], bad["discarded_proposals"]),
                         (2, 1, 2))
        self.assertEqual(result["provenance"], "synthetic")
        self.assertEqual(result["metric_kind"], "offline_greedy_trace_replay_modeled_costs")


if __name__ == "__main__":
    unittest.main()
