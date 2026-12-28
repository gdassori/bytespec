"""Offline contract tests; the fake pipeline never executes on an accelerator."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from speculative.ov_drafter import GreedyDrafter, load_drafter, require_same_tokenizer
from speculative.reference import verify_greedy


class DrafterTest(unittest.TestCase):
    def setUp(self):
        self.generate = Mock(return_value=SimpleNamespace(tokens=[[2, 3]]))
        self.drafter = GreedyDrafter(self.generate, lambda ids: ids, vocab_size=8,
                                     context_limit=6, eos=7)

    def test_encoded_greedy_and_reserve_bonus(self):
        self.assertEqual(self.drafter.propose([1], 4, 3), (2, 3))
        self.generate.assert_called_once_with([[1]], max_new_tokens=2, do_sample=False,
                                              num_beams=1, num_return_sequences=1,
                                              echo=False, eos_token_id=7)

    def test_context_limit(self):
        self.assertEqual(self.drafter.propose([1, 2, 3], 8, 8), (2, 3))
        self.assertEqual(self.generate.call_args.kwargs["max_new_tokens"], 2)

    def test_no_work_at_budget_boundary(self):
        self.assertEqual(self.drafter.propose([1], 4, 1), ())
        self.assertEqual(self.drafter.propose([1] * 5, 4, 4), ())
        self.assertEqual(self.drafter.propose([1], 0, 4), ())
        self.generate.assert_not_called()

    def test_resend_committed_prefix_after_rejection(self):
        proposed = self.drafter.propose([1], 2, 4)
        row = tuple(int(i == 4) for i in range(8))
        verified = verify_greedy(proposed, [row] * 3, eos=7)
        self.assertEqual(verified.rejected_index, 0)
        self.drafter.propose([1, *verified.emitted], 2, 3)
        self.assertEqual(self.generate.call_args.args[0], [[1, 4]])

    def test_eos_truncates(self):
        self.generate.return_value.tokens = [[7, 3]]
        self.assertEqual(self.drafter.propose([1], 2, 4), (7,))
        self.generate.return_value.tokens = [[7]]
        self.assertEqual(self.drafter.propose([1], 2, 4), (7,))

    def test_malformed_backend_results(self):
        for tokens in ([], [[2], [3]], [[2]], [[2, 3, 4]]):
            with self.subTest(tokens=tokens), self.assertRaises(RuntimeError):
                self.generate.return_value.tokens = tokens
                self.drafter.propose([1], 2, 4)
        self.generate.return_value.tokens = [[2, 8]]
        with self.assertRaises(ValueError):
            self.drafter.propose([1], 2, 4)

    def test_bad_inputs(self):
        for prefix, depth, remaining in (([], 1, 2), ([True], 1, 2), ([8], 1, 2),
                                         ([1] * 7, 1, 2), ([1], -1, 2), ([1], 1, -1)):
            with self.subTest(prefix=prefix, depth=depth, remaining=remaining), self.assertRaises(ValueError):
                self.drafter.propose(prefix, depth, remaining)
        self.generate.assert_not_called()

    def test_tokenizer_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft, target = Path(tmp) / "tokenizer.json", Path(tmp) / "target.json"
            draft.write_bytes(b"same")
            target.write_bytes(b"same")
            self.assertEqual(len(require_same_tokenizer(draft, target)), 64)
            target.write_bytes(b"different")
            with self.assertRaises(ValueError):
                load_drafter(draft.parent, target, device="NPU", vocab_size=8, context_limit=6, eos=7)
            with self.assertRaises(ValueError):
                load_drafter(draft.parent, target, device="AUTO", vocab_size=8, context_limit=6, eos=7)

    def test_explicit_npu_loader_and_tensor(self):
        pipe = SimpleNamespace(generate=self.generate)
        genai = SimpleNamespace(LLMPipeline=Mock(return_value=pipe))
        np = SimpleNamespace(asarray=Mock(return_value="array"), int64="i64")
        ov = SimpleNamespace(Tensor=Mock(return_value="tensor"))
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            tokenizer = model / "tokenizer.json"
            tokenizer.write_bytes(b"same")
            with patch.dict(sys.modules, {"openvino_genai": genai, "openvino": ov, "numpy": np}):
                draft = load_drafter(model, tokenizer, device="NPU", vocab_size=8,
                                     context_limit=6, eos=7)
                self.assertEqual(draft.propose([1], 2, 4), (2, 3))
        genai.LLMPipeline.assert_called_once_with(str(model), "NPU")
        np.asarray.assert_called_once_with([[1]], dtype="i64")
        ov.Tensor.assert_called_once_with("array")
        self.assertEqual(self.generate.call_args.args[0], "tensor")


if __name__ == "__main__":
    unittest.main()
