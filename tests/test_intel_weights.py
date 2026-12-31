"""Offline U27_1 physical layout and scalar reference checks."""
from io import BytesIO
import random
import struct
import unittest
from unittest.mock import Mock, patch

from benchmarks.native_runtime import intel_weights as weights
from speculative.qwen4_shared_repack import repack


def gguf(payload, width=2048, rows=5, kind=66, name=b"output_lo.weight"):
    header = (struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
              + struct.pack("<IQQIQ", 2, width, rows, kind, 32))
    return header + bytes(-len(header) % 32 + 32) + payload


def fixture():
    rng = random.Random(165)
    return b"".join(struct.pack("<e", (block - 41) / 256) + rng.randbytes(78)
                    for block in range(5 * 16))


class IntelWeightsTests(unittest.TestCase):
    def read(self, data, check=lambda: None):
        with patch.object(weights, "ROWS", 5), patch.object(weights, "CHUNK_ROWS", 2), \
                patch.object(weights.Path, "open", return_value=BytesIO(data)):
            return weights.load("core", check)

    def test_lane_orientation_and_independent_reference(self):
        raw = fixture()
        check = Mock()
        low, high, scales, x, references = self.read(gguf(raw), check)
        self.assertGreaterEqual(check.call_count, 3)
        self.assertTrue(all(isinstance(buf, bytearray) for buf in (low, high, scales, x)))
        self.assertEqual(list(map(len, (low, high, scales, x))), [5*16*64, 5*16*16, 5*16*4, 2048*4])
        activation = struct.unpack("<2048f", x)
        self.assertEqual(len(set(activation)), 8)
        self.assertTrue(all(value * 8 == int(value * 8) for value in activation))
        decoded = list(struct.iter_unpack("<e32b", repack(raw, 66)))
        for row in range(5):
            total = 0
            for col, value in enumerate(activation):
                block = row * 16 + col // 128
                lane = block * 16 + col % 16
                j = col % 128 // 16
                word, = struct.unpack_from("<I", low, 4 * lane)
                code = ((word >> (4 * j)) & 15) + 16 * ((high[lane] >> j) & 1) - 13
                scale, = struct.unpack_from("<f", scales, 4 * block)
                reference = decoded[row * 64 + col // 32]
                self.assertEqual((scale, code), (reference[0], reference[1 + col % 32]))
                total += scale * code * value
            self.assertEqual(total, references[row])

    def test_wrong_tensor_and_partial_blocks(self):
        raw = fixture()
        for kwargs in (dict(name=b"output_hi.weight"), dict(kind=64), dict(width=1920),
                       dict(width=2047), dict(rows=4)):
            with self.subTest(fields=kwargs), self.assertRaises(ValueError):
                self.read(gguf(raw, **kwargs))
        with self.assertRaises(ValueError):
            self.read(gguf(raw[:-1]))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.read(gguf(struct.pack("<e", float("inf")) + raw[2:]))
        with self.assertRaisesRegex(ValueError, "complete"):
            weights._pack(bytes(135), 0, bytearray(), bytearray(), bytearray())
