from types import SimpleNamespace
import unittest

from speculative.qwen4_mtp_inventory import describe_mtp


def fixture():
    field = lambda value: SimpleNamespace(contents=lambda: value)
    attrs = {"general.architecture": field("qwen4exp"),
             "qwen4exp.block_count": field(3),
             "qwen4exp.nextn_predict_layers": field(1),
             "prism.hadamard.version": field(3),
             "prism.hadamard.weight_names": field(["blk.2.nextn.eh_proj.weight",
                                                  "blk.1.attn_q.weight"])}
    names = [f"blk.2.nextn.{k}.weight" for k in
             ("eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up")]
    names += ["blk.2.ffn_gate_exps.weight", "blk.1.attn_q.weight",
              "token_embd.weight", "output_hi.weight", "output_lo.weight", "output_inv_perm"]
    tensors = [SimpleNamespace(name=n, tensor_type=SimpleNamespace(
        name="T3_1" if n.endswith("ffn_gate_exps.weight") else "F32"),
                               shape=[128, 2], n_bytes=64) for n in names]
    return SimpleNamespace(get_field=attrs.get, tensors=tensors)


class InventoryTests(unittest.TestCase):
    def test_scope_and_formats(self):
        report = describe_mtp(fixture())
        self.assertEqual(report["mtp_layer"], 2)
        self.assertEqual(report["output_mode"], "split")
        self.assertEqual(report["format_counts"], {"F32": 10, "T3_1": 1})
        self.assertEqual(report["native_ov_unlisted_tensors"], ["blk.2.ffn_gate_exps.weight"])
        self.assertEqual(report["selected_rotated_tensors"], ["blk.2.nextn.eh_proj.weight"])
        self.assertFalse(report["execution_verified"])

    def test_missing_split_or_mtp(self):
        for suffix in ("output_inv_perm", "nextn.eh_proj.weight"):
            reader = fixture()
            reader.tensors = [t for t in reader.tensors if not t.name.endswith(suffix)]
            with self.assertRaises(ValueError):
                describe_mtp(reader)

    def test_reject_duplicate(self):
        reader = fixture()
        reader.tensors.append(reader.tensors[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            describe_mtp(reader)


if __name__ == "__main__":
    unittest.main()
