import hashlib
import struct
import unittest

from speculative.qwen4_shared_repack import repack


class SharedRepackTests(unittest.TestCase):
    def test_uniform_and_scale_bytes(self):
        for kind, size, bias in ((66, 80, 13), (68, 108, 40)):
            scale = bytes.fromhex("0034")
            raw = scale + bytes(size-2) + scale + bytes([255])*(size-2)
            converted = repack(raw, kind)
            self.assertEqual(len(converted), 272)
            for block in range(8):
                piece = converted[34*block:34*(block+1)]
                self.assertEqual(piece[:2], scale)
                self.assertEqual(struct.unpack("<32b", piece[2:]),
                                 ((-bias if block < 4 else bias),)*32)

    def test_zero_scale_is_copied(self):
        raw = b"\x00\x80" + bytes(78)
        actual = repack(raw, 66)
        self.assertTrue(all(actual[i:i+2] == raw[:2] for i in range(0, 136, 34)))

    def test_pinned_upstream_oracle(self):
        # Digests from upstream dequantize, rounded to exact i8 codes
        # at a shared binary16 scale of 0.25.
        vectors = (
            (66, 80, "d2230fb934070bc15b0ff63d309a7e2adc1c21566b549bac00325e097fdeacfe"),
            (68, 108, "e007a764f98b3656be98304eace14b38a10320524af8807aa8215f8a1e1bfd9f"),
        )
        for kind, size, digest in vectors:
            raw = b"".join(b"\x00\x34" + bytes((i*73+j*31)%256 for j in range(size-2))
                           for i in range(13))
            self.assertEqual(hashlib.sha256(repack(raw, kind)).hexdigest(), digest)

    def test_invalid(self):
        for raw, kind in ((b"x",66), (b"",63)):
            with self.assertRaises(ValueError):
                repack(raw,kind)

if __name__ == "__main__":
    unittest.main()
