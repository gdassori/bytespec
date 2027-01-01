"""Check the Q8_0 MTP mat8 entry on the CPU SIMD16 simulator."""
from array import array
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest

U = ct.c_uint32


def source(rng, width, rows):
    stride = 34 * (width // 32)
    raw = bytearray(rng.randbytes(rows * stride))
    # Dyadic scales and 1/32 inputs make every partial sum exact in FP32.
    # The largest absolute numerator is 4096 * 128 * 4 * 3 < 2**24.
    for block, scale in enumerate((1/64, -2/64, 0., -3/64, 4/64)):
        lo, hi = struct.pack("<e", scale)
        start = block*34
        count = len(range(start, len(raw), 170))
        raw[start::170] = bytes([lo])*count
        raw[start+1::170] = bytes([hi])*count
    return bytes(raw), stride


def dot(raw, stride, row, x):
    codes = struct.iter_unpack("<e32b", raw[stride*row:stride*(row+1)])
    weights = (scale*q for scale, *block in codes for q in block)
    return math.fsum(w*v for w, v in zip(weights, x, strict=True))


class MtpQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "mat8.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-shared", "-fPIC",
                        str(root / "mat_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.run_q8 = ct.CDLL(str(lib)).simulate_q8
        cls.run_q8.argtypes, cls.run_q8.restype = [ct.c_void_p, ct.POINTER(U), ct.c_char_p], None
        cls.run_quad = ct.CDLL(str(lib)).simulate_q8_quad
        cls.run_quad.argtypes, cls.run_quad.restype = cls.run_q8.argtypes, None

    def test_paired_ingress_and_attention_rows(self):
        rng = Random(40)
        for width, rows, batch in ((4096, 2048, 2), (2048, 8192, 1)):
            raw, stride = source(rng, width, rows)
            x, y = 17, 29 + width*batch
            initial = array("f", [1.e6]) * (y + batch*rows + 19)
            initial[x:x+batch*width] = array("f", (rng.randint(-3, 3)/32 for _ in range(width*batch)))
            a = initial[:]
            p = (U*32)(x, y, width, rows, batch, 8, stride, 0, 0, 0, 0, 1, 256)
            self.run_q8(a.buffer_info()[0], p, raw)
            self.assertEqual(a[:y], initial[:y])
            self.assertEqual(a[-19:], initial[-19:])
            self.assertTrue(all(math.isfinite(v) and v != 1.e6 for v in a[y:-19]))
            for t in range(batch):
                values = a[x+t*width:x+(t+1)*width]
                for r in (0, 1, rows//2, rows-2, rows-1):
                    self.assertEqual(a[y+t*rows+r], dot(raw, stride, r, values))
                if batch == 2:
                    p[0], p[1], p[4] = x+t*width, y+t*rows, 1
                    self.run_q8(initial.buffer_info()[0], p, raw)
            if batch == 2:
                self.assertEqual(a.tobytes(), initial.tobytes())

    def test_four_ingress_lanes_match_two_paired_projections(self):
        rng = Random(49)
        scales = (0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x3555, 0x37a1)
        for width, rows in ((32, 1), (96, 3), (256, 7), (4096, 2048)):
            with self.subTest(width=width, rows=rows):
                stride = 34 * (width // 32)
                raw = bytearray(rng.randbytes(rows * stride))
                for i, scale in enumerate(scales):
                    lo, hi = struct.pack("<H", scale)
                    start = i * 34
                    count = len(range(start, len(raw), 272))
                    raw[start::272] = bytes([lo]) * count
                    raw[start+1::272] = bytes([hi]) * count
                raw = bytes(raw)
                x, y = 17, 28 + 4*width
                initial = array("f", [123456.0]) * (y + 4*rows + 19)
                initial[x:x+4*width] = array("f", (rng.uniform(-2, 2) for _ in range(4*width)))
                actual, expected = initial[:], initial[:]
                p = (U*32)(x, y, width, rows, 4, 8, stride)
                self.run_quad(actual.buffer_info()[0], p, raw)
                p[4] = 2
                self.run_q8(expected.buffer_info()[0], p, raw)
                p[0], p[1] = x+2*width, y+2*rows
                self.run_q8(expected.buffer_info()[0], p, raw)
                self.assertEqual(actual.tobytes(), expected.tobytes())
                self.assertEqual(actual[:y], initial[:y])
                self.assertEqual(actual[-19:], initial[-19:])

    def test_four_lane_candidate_rejects_invalid_descriptors(self):
        width, rows = 32, 3
        raw, stride = source(Random(14), width, rows)
        x, y = 17, 28 + 4*width
        initial = array("f", [123456.0]) * (y + 4*rows + 19)
        for index, value in ((2, 0), (2, 33), (2, 8193), (4, 2),
                             (5, 66), (6, stride+1), (7, 1), (13, 1)):
            with self.subTest(index=index, value=value):
                p = (U*32)(x, y, width, rows, 4, 8, stride)
                p[index] = value
                actual = initial[:]
                self.run_quad(actual.buffer_info()[0], p, raw)
                self.assertEqual(actual.tobytes(), initial.tobytes())

    def test_routed_gate_and_per_slot_down(self):
        rng = Random(408)
        rows, depth, k = 5, 256, 8
        selected = [0, 255, 16, 32, 1, 200, 76, 143]
        mapping = list(reversed(range(depth)))
        for width, per_slot in ((2048, 0), (512, 1)):
            raw, stride = source(rng, width, rows*depth)
            a = array("f", selected + mapping)
            x = len(a)
            a.extend(rng.randint(-3, 3)/32 for _ in range(width*(k if per_slot else 1)))
            y = len(a)
            a.extend([1.e6]*(rows*k+17))
            expected = a[:]
            for slot, expert in enumerate(selected):
                start = x + per_slot*width*slot
                values = a[start:start+width]
                for r in range(rows):
                    expected[y+slot*rows+r] = dot(raw, stride, mapping[expert]*rows+r, values)
            p = (U*32)(x, y, width, rows, 1, 8, stride, k, 0, k, per_slot, depth, depth)
            self.run_q8(a.buffer_info()[0], p, raw)
            self.assertEqual(a, expected)
