import hashlib
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from speculative.qwen4_ternary_bridge import (
    decode_groups, dense_f32, repack_q4_0, iter_tensor_groups,
)


@unittest.skipIf(np is None, "Numeric dependencies not installed")
class TernaryBridgeTests(unittest.TestCase):
    def test_t3_1_and_t3_3_uniform_trits(self):
        # All zero bytes encode trit 0 (-1); a byte of 255 encodes trit 2 (+1).
        for name, scales in (("T3_1", [0.25]), ("T3_3", [0.25, 0.5])):
            with self.subTest(name=name):
                header = np.asarray(scales, dtype="<f2").view(np.uint8)
                raw = np.stack([np.concatenate((header, np.full(26, c, np.uint8)))
                                for c in (0, 255)])
                codes, actual = decode_groups(raw, name)
                np.testing.assert_array_equal(codes[0], -1)
                np.testing.assert_array_equal(codes[1], 1)
                np.testing.assert_array_equal(actual, [scales, scales])
                expected = dense_f32(codes, actual)
                packed = repack_q4_0(codes, actual).reshape(2, 4, 18)
                half = np.ascontiguousarray(packed[..., :2]).view("<f2").astype(np.float32)
                nibbles = np.concatenate((packed[..., 2:] & 15, packed[..., 2:] >> 4), axis=-1)
                decoded = ((nibbles.astype(np.int8) - 8) * half).reshape(2, 128)
                np.testing.assert_array_equal(decoded, expected)

    def test_q4_nibble_order_asymmetric(self):
        codes = np.zeros((1, 1, 64), np.int8)
        codes[0, 0, 0] = -1
        codes[0, 0, 16] = 1
        packed = repack_q4_0(codes, np.array([[0.25]], np.float32))
        self.assertEqual(packed[0, 2], 0x97)
        self.assertEqual(packed[0, 3], 0x88)

    def test_t3_2_fp32_grid(self):
        raw = np.zeros((1, 108), np.uint8)
        raw[0, :4] = [0, 8, 9, 40]
        codes, scales = decode_groups(raw, "T3_2")
        np.testing.assert_array_equal(codes, -1)
        np.testing.assert_array_equal(scales, np.array([[0, 2**-10,
                                                         2**(-319/32), 2**-9]], np.float32))
        with self.assertRaisesRegex(ValueError, "exactly"):
            repack_q4_0(codes, scales)
        np.testing.assert_array_equal(dense_f32(codes, scales)[0, 256:384],
                                      -scales[0, 2])

    def test_pinned_codec_nonuniform_fixtures(self):
        # Raw bytes and little-endian F32 digest from pinned gguf-py codec.
        fixtures = {
            "T3_1": ("f027e76f8ef1560f028efb72f1002ffe8efb560fbc6691cc3332bc66",
                     "83b6c59cd42c41ea3bf5fbe128d97c751fbd9647bf0cdc83491e106f4a430a2c"),
            "T3_2": ("9f9f9f9fe76f3092bb3092bb8ef1560f028efb72f1002ffe8efb560fbc6691cc3332bc66022ffb72f1560ffe8efb720f022ffe7c91e83332b3669ae5f1560faa8efb7205562ffed1fb560faa3335b3bb9a9033352ffe7205560ffed1fb720eaa2ffed105cfbb9a911734cfb1",
                     "7b70176fca4587bc92a96f7859ba159932d849d1a5b1c20706657c31712d2129"),
            "T3_3": ("ef27f027e76f8ef1560f028efb72f1002ffe8efb560fbc6691cc3332bc66",
                     "760e79cae07ceb03034a342c5f9a5d61de1c689d7b4bfcb4d406e68740c9abf2"),
        }
        for name, (raw, digest) in fixtures.items():
            with self.subTest(name=name):
                packed = np.frombuffer(bytes.fromhex(raw), np.uint8)[None, :]
                actual = dense_f32(*decode_groups(packed, name))
                self.assertEqual(hashlib.sha256(actual.astype("<f4").tobytes()).hexdigest(),
                                 digest)

    def test_reader_tensor_chunks_keep_expert_order(self):
        raw = np.zeros((2, 3, 28), np.uint8)
        raw[..., :2] = np.arange(1, 7, dtype="<f2").reshape(2, 3, 1).view(np.uint8)
        tensor = SimpleNamespace(tensor_type=SimpleNamespace(name="T3_1"),
                                 shape=[128, 3, 2], data=raw)
        chunks = list(iter_tensor_groups(tensor, rows_per_chunk=4))
        self.assertEqual([x[0] for x in chunks], [0, 4])
        dense = np.concatenate([dense_f32(c, s) for _, c, s in chunks])
        np.testing.assert_array_equal(dense[:, 0], -np.arange(1, 7))
        with self.assertRaises(ValueError):
            list(iter_tensor_groups(SimpleNamespace(**(vars(tensor) | {"shape": [128, 6]}))))

    def test_reject_invalid(self):
        for raw, fmt in ((np.zeros((1, 27), np.uint8), "T3_1"),
                         (np.zeros((1, 28), np.float32), "T3_1"),
                         (np.zeros((1, 28), np.uint8), "unknown")):
            with self.assertRaises(ValueError):
                decode_groups(raw, fmt)
        with self.assertRaises(ValueError):
            repack_q4_0(np.full((1, 1, 64), 2, np.int8), np.ones((1, 1), np.float32))

if __name__ == "__main__":
    unittest.main()
