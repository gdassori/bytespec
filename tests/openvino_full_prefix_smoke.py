"""Run with the pinned OpenVINO CPU CI environment, not a throughput test."""
import unittest

import numpy as np
import openvino as ov

from speculative.cached_generate import generate_cached
from speculative.full_prefix_target import from_openvino_compiled


class OpenVINOFullPrefixSmoke(unittest.TestCase):
    def test_dynamic_causal_logits(self):
        ops = ov.opset13
        ids = ops.parameter([1, -1], np.int64, name="input_ids")
        ids.output(0).get_tensor().set_names({"input_ids"})
        # Each causal row predicts its input token; dynamic sequence length
        # exercises backend buffer reuse and rollback across different shapes.
        expanded = ops.unsqueeze(ids, ops.constant(np.array([2], dtype=np.int64)))
        matches = ops.equal(expanded, ops.constant(np.arange(13, dtype=np.int64)))
        logits = ops.convert(matches, "f32")
        model = ov.Model([logits], [ids])
        model.output(0).get_tensor().set_names({"logits"})
        compiled = ov.Core().compile_model(model, "CPU")

        class Draft:
            def propose(self, prefix, depth, remaining):
                return (3,) * min(1, depth)

        settings = dict(vocab_size=13, context_limit=12)
        prompt = (1, 2)
        baseline = from_openvino_compiled(compiled, prompt, **settings)
        target = from_openvino_compiled(compiled, prompt, **settings)
        expected = generate_cached(baseline, prompt, depth=0, max_new_tokens=5,
                                   eos=12, **settings)
        actual = generate_cached(target, prompt, depth=2, max_new_tokens=5,
                                 eos=12, drafter=Draft(), **settings)
        self.assertEqual(expected.emitted, (2,) * 5)
        self.assertEqual(actual.emitted, expected.emitted)
        self.assertEqual(target.next_logits(), baseline.next_logits())
        self.assertEqual(target.length, baseline.length)
        self.assertIsNotNone(actual.blocks[0].verification.rejected_index)
        target.truncate(len(prompt))
        self.assertEqual(target.next_logits()[2], 1.0)


    def test_dynamic_mask_and_position_ports(self):
        ops = ov.opset13

        def parameter(name):
            result = ops.parameter([1, -1], np.int64, name=name)
            result.output(0).get_tensor().set_names({name})
            return result

        ids = parameter("input_ids")
        mask = parameter("attention_mask")
        pos = parameter("position_ids")
        values = ops.add(ops.add(ids, ops.multiply(mask, ops.constant(np.int64(2)))), pos)
        expanded = ops.unsqueeze(values, ops.constant(np.array([2], dtype=np.int64)))
        logits = ops.convert(
            ops.equal(expanded, ops.constant(np.arange(13, dtype=np.int64))), "f32")
        model = ov.Model([logits], [mask, ids, pos])
        model.output(0).get_tensor().set_names({"logits"})
        compiled = ov.Core().compile_model(model, "CPU")
        target = from_openvino_compiled(compiled, (1, 2), vocab_size=13, context_limit=12)
        self.assertEqual(target.next_logits()[5], 1.0)
        rows = target.append((5,))
        self.assertEqual(rows[0][9], 1.0)
        target.truncate(2)
        self.assertEqual(target.next_logits()[5], 1.0)


if __name__ == "__main__":
    unittest.main()
