from io import BytesIO
import struct
import unittest

from speculative.qwen4_gguf_header import read_directory
from speculative.qwen4_mtp_inventory import describe_mtp


def string(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def fixture(*, overlap=False, invalid_type=False):
    names = [f"blk.2.nextn.{k}.weight" for k in
             ("eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up")]
    names += ["token_embd.weight", "blk.2.ffn_gate_exps.weight"]
    meta = (string("general.architecture") + struct.pack("<I", 8) + string("qwen4exp") +
            string("qwen4exp.block_count") + struct.pack("<II", 4, 3) +
            string("qwen4exp.nextn_predict_layers") + struct.pack("<II", 4, 1) +
            string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) +
            string("token1") + string("token2"))
    infos = bytearray()
    data = bytearray()
    for i, name in enumerate(names):
        ternary = name.endswith("ffn_gate_exps.weight")
        kind = 63 if ternary else 0
        if invalid_type and ternary:
            kind = 999
        shape = (128, 2) if ternary else (2, 2)
        infos += string(name) + struct.pack("<IQQIQ", 2, *shape, kind,
                                             0 if overlap and i == 1 else len(data))
        data += bytes(56 if ternary else 16)
        data += bytes((-len(data)) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(names), 4) + meta + infos
    return header + bytes((-len(header)) % 32) + data


class HeaderTests(unittest.TestCase):
    def test_inventory_and_bounded_reader(self):
        raw = fixture()
        stream = BytesIO(raw)
        calls = []
        reader = read_directory(stream, len(raw), lambda: calls.append(1))
        self.assertLess(stream.tell(), len(raw))
        self.assertNotIn("tokenizer.ggml.tokens", reader.metadata)
        report = describe_mtp(reader)
        self.assertEqual(report["format_counts"], {"F32":7, "T3_1":1})
        self.assertEqual(report["packed_bytes"], 7 * 16 + 56)
        self.assertGreaterEqual(len(calls), 3)

    def test_rejects_invalid_spans_and_type(self):
        for raw in (fixture(overlap=True), fixture(invalid_type=True), fixture()[:-56]):
            with self.assertRaises(ValueError):
                read_directory(BytesIO(raw), len(raw))

    def test_rejects_truncated_header_and_bad_version(self):
        for raw in (b"GGUF", b"GGUF" + struct.pack("<I", 2) + bytes(100)):
            with self.assertRaises(ValueError):
                read_directory(BytesIO(raw), len(raw))

if __name__ == "__main__":
    unittest.main()
