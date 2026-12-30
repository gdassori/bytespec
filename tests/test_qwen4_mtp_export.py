import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import struct
import unittest

from speculative.qwen4_gguf_header import read_directory
from speculative.qwen4_mtp_export import _export, _string, export_core
from speculative.qwen4_shared_repack import repack


def fixture(permutation=(2, 0, 1), rotated=False):
    def scalar(key, value):
        return _string(key) + struct.pack("<II", 4, value)

    fields = [
        _string("general.architecture") + struct.pack("<I", 8) + _string("qwen4exp"),
        scalar("qwen4exp.block_count", 3),
        scalar("qwen4exp.nextn_predict_layers", 1),
        scalar("qwen4exp.embedding_length_per_layer_input", 128),
        scalar("qwen4exp.ple.ngram_size", 3),
        scalar("split.count", 2),
        scalar("general.file_type", 99),
        _string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3)
        + b"".join(_string(t) for t in ("a", "b", "c")),
    ]
    if rotated:
        fields.append(_string("prism.hadamard.weight_names") + struct.pack("<IIQ", 9, 8, 1)
                      + _string("token_embd.weight"))
    layer = [(f"blk.2.nextn.{k}.weight", (2,), 0, struct.pack("<ff", i, i+1))
             for i, k in enumerate(("eh_proj", "enorm", "hnorm", "hc_head_norm",
                                    "hc_head_down", "hc_head_up"))]
    emb = b"\x00\x34" + bytes(78)
    hi = b"\x00\x38" + bytes(106)
    lo1 = b"\x00\x3c" + bytes(78)
    lo2 = b"\x00\x40" + bytes(78)
    tensors = layer + [
        ("blk.0.attn_q.weight", (2,), 0, bytes(8)),
        ("token_embd.weight", (128, 3), 66, emb*3),
        ("output_hi.weight", (128, 1), 68, hi),
        ("output_lo.weight", (128, 2), 66, lo1+lo2),
        ("output_inv_perm", (3,), 26, struct.pack("<iii", *permutation)),
    ]
    info, data = bytearray(), bytearray()
    for name, shape, kind, payload in tensors:
        info += _string(name) + struct.pack("<I", len(shape))
        info += struct.pack("<" + "Q"*len(shape), *shape)
        info += struct.pack("<IQ", kind, len(data))
        data += payload
        data += bytes((-len(data)) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)) + b"".join(fields) + info
    raw = header + bytes((-len(header)) % 32) + data
    expected = repack(lo2, 66) + repack(hi, 68) + repack(lo1, 66)
    return raw, expected


class ExportTests(unittest.TestCase):
    def test_export_preserves_metadata_layer_and_vocab_order(self):
        raw, expected = fixture()
        src, dst = BytesIO(raw), BytesIO()
        directory = read_directory(src, len(raw))
        report = _export(src, dst, directory, lambda: None)
        new = dst.getvalue()
        dst.seek(0)
        out = read_directory(dst, len(new))
        tensors = {t.name: t for t in out.tensors}
        self.assertEqual(report["tensors"], 8)
        self.assertFalse(report["execution_verified"])
        self.assertNotIn("blk.0.attn_q.weight", tensors)
        self.assertNotIn("output_inv_perm", tensors)
        self.assertNotIn("split.count", out.metadata_spans)
        self.assertNotIn("qwen4exp.ple.ngram_size", out.metadata_spans)
        self.assertNotIn("qwen4exp.embedding_length_per_layer_input", out.metadata_spans)
        a,b = directory.metadata_spans["tokenizer.ggml.tokens"]
        c,d = out.metadata_spans["tokenizer.ggml.tokens"]
        self.assertEqual(raw[a:b], new[c:d])
        for old in directory.tensors:
            if old.name.startswith("blk.2."):
                n = tensors[old.name]
                start = directory.data_base + old.offset
                other = out.data_base + n.offset
                self.assertEqual(raw[start:start+old.n_bytes], new[other:other+n.n_bytes])
        output = tensors["output.weight"]
        start = out.data_base+output.offset
        self.assertEqual(new[start:start+output.n_bytes], expected)
        self.assertEqual(output.kind, 8)

    def test_exclusive_atomic_export_and_abort(self):
        raw, _ = fixture()
        digest = hashlib.sha256(raw).hexdigest()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "core.gguf", root / "draft.gguf"
            source.write_bytes(raw)
            with patch("speculative.qwen4_mtp_export.CORE_BYTES", len(raw)), \
                 patch("speculative.qwen4_mtp_export.CORE_SHA256", digest):
                def abort():
                    if any(root.glob(".qwen4-mtp-*")):
                        raise RuntimeError("guard stop")

                with self.assertRaisesRegex(RuntimeError, "guard stop"):
                    export_core(source, output, abort)
                self.assertFalse(output.exists())
                self.assertFalse(list(root.glob(".qwen4-mtp-*")))
                report = export_core(source, output)
                original = output.read_bytes()
                self.assertEqual(hashlib.sha256(original).hexdigest(), report["sha256"])
                with self.assertRaises(FileExistsError):
                    export_core(source, output)
                self.assertEqual(output.read_bytes(), original)
                self.assertFalse(list(root.glob(".qwen4-mtp-*")))

    def test_reject_non_bijective_and_rotated(self):
        for raw, _ in (fixture(permutation=(2, 2, 1)), fixture(rotated=True)):
            source = BytesIO(raw)
            with self.assertRaises(ValueError):
                _export(source, BytesIO(), read_directory(source,len(raw)), lambda: None)


if __name__ == "__main__":
    unittest.main()
