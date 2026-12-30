import random
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from speculative.cached_generate import generate_cached
from speculative.full_prefix_target import FullPrefixTarget, from_openvino_compiled


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class FullPrefixTargetTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.calls = []

    def infer(self, ids):
        np = self.np
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(ids.ndim, 2)
        self.assertEqual(ids.shape[0], 1)
        self.calls.append(tuple(ids[0].tolist()))
        rows = np.zeros((1, ids.shape[1], 13), dtype=np.float32)
        for i in range(ids.shape[1]):
            rows[0, i, (int(ids[0, :i+1].sum()) + i) % 13] = 1
        return rows

    def make(self, prompt=(1, 2), infer=None):
        return FullPrefixTarget(self.infer if infer is None else infer, prompt,
                                vocab_size=13, context_limit=18)

    def test_rows_and_truncate(self):
        target = self.make()
        expected = target.next_logits()
        rows = target.append((3, 4))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], self.make((1, 2, 3)).next_logits())
        self.assertEqual(rows[1], target.next_logits())
        target.truncate(2)
        self.assertEqual(target.next_logits(), expected)
        self.assertEqual(self.calls[-1], (1, 2))
        count = len(self.calls)
        target.truncate(2)
        self.assertEqual(len(self.calls), count)

    def test_invalid_logits_and_atomic_append(self):
        for bad in (
            self.np.zeros((1, 3, 12), dtype=float),
            self.np.zeros((1, 3, 13), dtype=int),
            self.np.full((1, 3, 13), self.np.nan),
            self.np.full((1, 3, 13), self.np.inf),
        ):
            def infer(ids):
                return self.infer(ids) if ids.shape[1] == 2 else bad

            target = self.make(infer=infer)
            before = target.next_logits()
            with self.assertRaises(ValueError):
                target.append((3,))
            self.assertEqual(target.length, 2)
            self.assertEqual(target.next_logits(), before)

    def test_extended_precision_is_not_published_as_infinity(self):
        np = self.np
        if np.dtype(np.longdouble).itemsize > 8:
            def infer(ids):
                return np.full((1, ids.shape[1], 13), np.finfo(np.longdouble).max,
                               dtype=np.longdouble)

            with self.assertRaises(ValueError):
                self.make(infer=infer)

    def test_failed_truncate_preserves_state(self):
        def infer(ids):
            if ids.shape[1] == 3:
                raise OSError("backend failure")
            return self.infer(ids)

        target = self.make(infer=infer)
        target.append((3, 4))
        before = target.next_logits()
        with self.assertRaises(OSError):
            target.truncate(3)
        self.assertEqual(target.length, 4)
        self.assertEqual(target.next_logits(), before)

    def test_input_validation_and_buffer_reuse(self):
        np = self.np
        buffer = np.zeros((1, 18, 13), dtype=np.float32)

        def infer(ids):
            buffer.fill(float(ids.shape[1]))
            return buffer[:, :ids.shape[1], :]

        target = self.make(infer=infer)
        before = target.next_logits()
        target.append((3,))
        self.assertEqual(before, (2.0,) * 13)
        self.assertEqual(target.next_logits(), (3.0,) * 13)
        for bad in ((), (True,), (-1,), (13,), (0,) * 18):
            with self.assertRaises(ValueError):
                target.append(bad)
        self.assertEqual(target.length, 3)

    def test_seeded_generation_parity(self):
        rng = random.Random(156)

        class Draft:
            def propose(self, prefix, depth, remaining):
                result = []
                for _ in range(depth):
                    token = rng.randrange(13)
                    result.append(token)
                    if token == 12:
                        break
                return result

        for _ in range(120):
            prompt = tuple(rng.randrange(12) for _ in range(rng.randrange(1, 5)))
            kwargs = dict(vocab_size=13, context_limit=18, eos=12,
                          max_new_tokens=rng.randrange(1, 20))
            control = self.make(prompt)
            target = self.make(prompt)
            expected = generate_cached(control, prompt, depth=0, **kwargs)
            actual = generate_cached(target, prompt, depth=rng.randrange(1, 5),
                                     drafter=Draft(), **kwargs)
            self.assertEqual(actual.emitted, expected.emitted)
            self.assertEqual(actual.terminated, expected.terminated)
            self.assertEqual(target.length, control.length)
            self.assertEqual(target.next_logits(), control.next_logits())

    def test_openvino_contract_and_state_guard(self):
        class Port:
            def __init__(self, name, dtype="i64"):
                self.name, self.dtype = name, dtype

            def get_names(self):
                return {self.name}

            def get_element_type(self):
                return SimpleNamespace(get_type_name=lambda: self.dtype)

        class Request:
            def __init__(self, stateful=False):
                self.stateful = stateful

            def query_state(self):
                return [object()] if self.stateful else []

            def infer(inner, inputs):
                inner.output = self.infer(inputs[0])

            def get_output_tensor(inner, index):
                self.assertEqual(index, 0)
                return SimpleNamespace(data=inner.output)

        def compiled(request):
            return SimpleNamespace(inputs=[Port("input_ids")], outputs=[Port("logits", "f32")],
                                   create_infer_request=lambda: request)

        kwargs = dict(vocab_size=13, context_limit=18)
        target = from_openvino_compiled(compiled(Request()), (1, 2), **kwargs)
        self.assertEqual(target.next_logits(), self.make().next_logits())
        class MaskedRequest(Request):
            def infer(inner, inputs):
                ids = inputs[1]
                self.np.testing.assert_array_equal(inputs[0], self.np.ones_like(ids))
                self.np.testing.assert_array_equal(
                    inputs[2], self.np.arange(ids.shape[1], dtype=self.np.int64)[None, :])
                inner.output = self.infer(ids)

        masked = compiled(MaskedRequest())
        masked.inputs = [Port("attention_mask"), Port("input_ids"), Port("position_ids")]
        masked_target = from_openvino_compiled(masked, (1, 2), **kwargs)
        self.assertEqual(masked_target.next_logits(), target.next_logits())
        calls = len(self.calls)
        with self.assertRaisesRegex(ValueError, "Stateful"):
            from_openvino_compiled(compiled(Request(True)), (1, 2), **kwargs)
        bad = compiled(Request())
        bad.inputs.append(Port("past_key_values.0.key"))
        with self.assertRaisesRegex(ValueError, "int64 input_ids"):
            from_openvino_compiled(bad, (1, 2), **kwargs)
        bad = compiled(Request())
        bad.inputs = [Port("input_ids", "i32")]
        with self.assertRaisesRegex(ValueError, "int64"):
            from_openvino_compiled(bad, (1, 2), **kwargs)
        bad = compiled(Request())
        bad.outputs = [Port("logits", "bf16")]
        with self.assertRaisesRegex(ValueError, "f16/f32/f64"):
            from_openvino_compiled(bad, (1, 2), **kwargs)
        self.assertEqual(len(self.calls), calls)


if __name__ == "__main__":
    unittest.main()
