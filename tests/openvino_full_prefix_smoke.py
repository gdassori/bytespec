"""Run with the pinned OpenVINO CPU CI environment, not a throughput test."""
import unittest

import numpy as np
import openvino as ov

from openvino_mtp_draft_smoke import Qwen4MtpDraftSmoke

from speculative.cached_generate import generate_cached
from speculative.full_prefix_target import from_openvino_compiled
from speculative.qwen4_mtp_hc import (build_mix_model, build_combine_model,
                                      mix_reference, combine_reference)
from speculative.qwen4_ternary_bridge import build_ternary_matmul, decode_groups, dense_f32
from speculative.qwen4_mtp_ingress import build_ingress_model, ingress_reference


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


class Qwen4MTPIngressSmoke(unittest.TestCase):
    def test_cpu_matches_reference(self):
        token = [3., 4.]
        hidden = [[1., 0.], [0., 2.]]
        enorm = [2., 3.]
        hnorm = [[4., 5.], [6., 7.]]
        projection = [[2., 0., 1., 0.], [0., 3., 0., 1.]]
        model = build_ingress_model(enorm, hnorm, projection, epsilon=0.5)
        compiled = ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        result = compiled([np.array([token], np.float32),
                           np.array(hidden, np.float32)])[0]
        expected = ingress_reference(token, hidden, enorm, hnorm, projection, epsilon=0.5)
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


class Qwen4MTPHyperConnectionSmoke(unittest.TestCase):
    def test_mix_and_scatter_cpu(self):
        residual = [[2., -1.], [0.25, 3.]]
        norm = [[1., 2.], [3., 4.]]
        down = [[1., -2., 0.5, 3.], [0.25, 1., -1., 2.]]
        up = [[1., 2.], [0.5, 1.], [-2., 1.], [3., -1.]]
        inject = [[1., 1., 0., 0.], [0., 0., 1., -2.]]
        core = ov.Core()
        config = {"INFERENCE_PRECISION_HINT": "f32"}
        r = np.asarray(residual, np.float32)
        for weight in (None, inject):
            expected, raw = mix_reference(residual, norm, down, up,
                                          epsilon=0.5, inject=weight)
            graph = build_mix_model(norm, down, up, epsilon=0.5, inject=weight)
            compiled = core.compile_model(graph, "CPU", config)
            result = compiled([r])
            self.assertEqual(len(compiled.outputs), 1 if weight is None else 2)
            np.testing.assert_allclose(result[0], expected, rtol=1e-5, atol=1e-5)
            if weight is not None:
                np.testing.assert_allclose(result[1], raw, rtol=1e-5, atol=1e-5)
                block = np.asarray([1.2, -0.75], np.float32)
                scatter = core.compile_model(build_combine_model(hc=2, d=2), "CPU", config)
                actual = scatter([r, block, result[1]])[0]
                np.testing.assert_allclose(actual, combine_reference(residual, block, raw),
                                           rtol=1e-5, atol=1e-5)


class Qwen4TernarySmoke(unittest.TestCase):
    def test_packed_ternary_matmul_cpu(self):
        core = ov.Core()
        # Keep this reference control free from implicit activation quantization.
        config = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}
        for fmt, size, header in (("T3_1", 28, bytes.fromhex("0034")),
                                  ("T3_3", 30, bytes.fromhex("00340038")),
                                  ("T3_2", 108, bytes([8, 9, 40, 41]))):
            with self.subTest(fmt=fmt):
                raw = np.stack([np.frombuffer(header + bytes([fill]) *
                                              (size - len(header)), dtype=np.uint8)
                                for fill in (0, 255)])
                codes, scales = decode_groups(raw, fmt)
                dense = dense_f32(codes, scales)
                x = np.linspace(-0.2, 0.7, dense.shape[1], dtype=np.float32)[None, :]
                graph = build_ternary_matmul(codes, scales)
                compiled = core.compile_model(graph, "CPU", config)
                actual = compiled([x])[0]
                np.testing.assert_allclose(actual, x @ dense.T, rtol=1e-5, atol=1e-5)


class Qwen4Q8ProjectionSmoke(unittest.TestCase):
    def test_q8_projection_on_hosted_cpu(self):
        import struct
        from speculative.qwen4_q8_0 import build_q8_0_matmul

        rows = []
        expected = []
        for r in range(5):
            packed = bytearray()
            dense = []
            for g in range(3):
                scale = [0.25, -0.125, 0.5][(r + g) % 3]
                values = [((r * 31 + g * 17 + k * 7) % 256) - 128
                          for k in range(32)]
                packed.extend(struct.pack("<e32b", scale, *values))
                dense.extend(scale * v for v in values)
            rows.append(packed)
            expected.append(dense)
        graph = build_q8_0_matmul(np.array(rows, dtype=np.uint8))
        compiled = ov.Core().compile_model(
            graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32",
                           "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0})
        self.assertEqual(list(compiled.get_property("EXECUTION_DEVICES")), ["CPU"])
        weights = np.array(expected, dtype=np.float32)
        for x in (np.zeros((1, 96), np.float32),
                  np.arange(96, dtype=np.float32)[None, :] / 128,
                  np.linspace(-1, 1, 96, dtype=np.float32)[None, :]):
            np.testing.assert_allclose(compiled([x])[0], x @ weights.T,
                                       rtol=1e-5, atol=1e-4)


class Qwen4FrontSmoke(unittest.TestCase):
    def test_packed_front_cpu(self):
        from speculative.qwen4_mtp_front import build_front
        from test_qwen4_mtp_front import fixture
        weights, token, hidden, oracle = fixture()
        compiled = ov.Core().compile_model(
            build_front(weights), "CPU",
            {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0})
        self.assertEqual(list(compiled.get_property("EXECUTION_DEVICES")), ["CPU"])
        outputs = compiled([token, hidden])
        for i, expected in enumerate(oracle):
            np.testing.assert_allclose(outputs[i], expected, rtol=1e-5, atol=1e-5)


class Qwen4FrontQKVSmoke(unittest.TestCase):
    def test_front_through_pre_rope_on_cpu(self):
        from dataclasses import replace
        from speculative.qwen4_mtp_qkv import build_front_qkv
        from test_qwen4_mtp_front import fixture as make_front
        from test_qwen4_mtp_qkv import fixture as make_qkv

        front, token, hidden, expected = make_front()
        qkv, _, projected = make_qkv(expected[1])
        with self.assertRaises(ValueError):
            build_front_qkv(front, replace(qkv, epsilon=1e-3))
        graph = build_front_qkv(front, qkv)
        compiled = ov.Core().compile_model(
            graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32",
                           "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0})
        self.assertEqual(list(compiled.get_property("EXECUTION_DEVICES")), ["CPU"])
        actual = compiled([token, hidden])
        self.assertEqual(len(actual), 7)
        for i, reference in enumerate((*expected, *projected)):
            np.testing.assert_allclose(actual[i], reference, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

