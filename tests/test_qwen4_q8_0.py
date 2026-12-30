"""Q8_0 codec controls independent of OpenVINO and the external runtime."""
import math
import random
import struct
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from speculative.qwen4_q8_0 import decode_q8_0


@unittest.skipIf(np is None, "Numeric dependencies not installed")
class Q8ProjectionTests(unittest.TestCase):
    def test_multirow_matches_struct_oracle(self):
        rng = random.Random(231)
        rows = []
        reference = []
        for r in range(7):
            packed = bytearray()
            expected = []
            for g in range(5):
                scale = (0., -0., 2**-24, -0.5, 65504.)[(r + g) % 5]
                q = [rng.randrange(-128, 128) for _ in range(32)]
                block = struct.pack("<e32b", scale, *q)
                packed.extend(block)
                d, *coefficients = struct.unpack("<e32b", block)
                expected.extend(d * c for c in coefficients)
            rows.append(packed)
            reference.append(expected)
        raw = np.array(rows, dtype=np.uint8)
        codes, scales = decode_q8_0(raw)
        self.assertEqual(codes.shape, (7, 5, 32))
        self.assertEqual(scales.shape, (7, 5))
        self.assertEqual(codes.dtype, np.int8)
        self.assertEqual(scales.dtype, np.float16)
        actual = (codes.astype(np.float32) * scales.astype(np.float32)[..., None])
        expected = np.asarray(reference, np.float32).reshape(7, 5, 32)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_strided_readonly_rows_are_copied(self):
        packed = struct.pack("<e32b", 0.25, *range(-16, 16))
        storage = np.zeros((4, 68), np.uint8)
        storage[:, ::2] = np.frombuffer(packed, np.uint8)
        raw = storage[::2, ::2]
        raw.flags.writeable = False
        codes, scales = decode_q8_0(raw)
        self.assertTrue(codes.flags.c_contiguous and scales.flags.c_contiguous)
        storage.fill(0)
        np.testing.assert_array_equal(codes[:, 0], np.tile(np.arange(-16, 16), (2, 1)))
        np.testing.assert_array_equal(scales, [[0.25], [0.25]])

    def test_reject_partial_rows_wrong_dtype_and_nonfinite(self):
        for raw in (np.zeros((2, 17), np.uint8), np.zeros((0, 34), np.uint8),
                    np.zeros((2, 34), np.int8), np.zeros(34, np.uint8),
                    np.zeros((2, 0), np.uint8)):
            with self.subTest(shape=raw.shape, dtype=raw.dtype), self.assertRaises(ValueError):
                decode_q8_0(raw)
        for scale in (math.inf, -math.inf, math.nan):
            raw = np.frombuffer(struct.pack("<e32b", scale, *([0] * 32)), np.uint8)[None, :]
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                decode_q8_0(raw)


if __name__ == "__main__":
    unittest.main()
