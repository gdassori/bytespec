"""GPU row format, two-position reuse and expert slot selection."""
import ctypes as ct
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

from speculative.qwen4_shared_repack import repack

U, F = ct.c_uint32, ct.c_float


def fixture(rng, kind, width):
    """Make an encoded row and a per-column reference in original order."""
    if kind in (0, 1):
        values = [rng.randrange(-10, 11)/8 for _ in range(width)]
        values[0] = 2**-24
        return struct.pack(f"<{width}" + ("f" if kind == 0 else "e"), *values), values
    raw, values = bytearray(), []
    if kind == 8:
        for _ in range(width // 32):
            codes = [rng.randrange(-128, 128) for _ in range(32)]
            raw += struct.pack("<e32b", -0.125, *codes)
            values.extend(c * -0.125 for c in codes)
    elif kind in (66, 68):
        for _ in range(width // 128):
            raw += struct.pack("<e", 0.25) + rng.randbytes(78 if kind == 66 else 106)
        for scale, *codes in struct.iter_unpack("<e32b", repack(bytes(raw), kind)):
            values.extend(scale*c for c in codes)
    elif kind == 67:
        for _ in range(width // 512):
            block = bytes([0, 1, 159, 255]) + rng.randbytes(104)
            raw += block
            for b in range(4):
                d = block[b]
                scale = F(2**((d-328)/32)).value if d else 0
                for i in range(128):
                    c, r = divmod(i, 32)
                    j, k = divmod(r, 4)
                    if j < 5:
                        ix, digit = 12 + 24*b + 4*c + k, j
                    elif j < 7:
                        ix, digit = 28 + 24*b + 2*c + j-5, k
                    elif k < 2:
                        ix, digit = 28 + 24*b + 2*c + k, 4
                    else:
                        ix, digit = 4 + 2*b + c//2, 2*(c%2) + k-2
                    values.append((((block[ix]*3**digit % 256)*3 >> 8)-1)*scale)
    else:
        assert kind == 64
        for _ in range(width // 128):
            # Encode base-5 triples and their interleaved pair.
            codes = [rng.randrange(5) for _ in range(128)]
            block, extras = bytearray(32), 0
            for i in range(16):
                g, col = divmod(i, 4)
                a, b, c, d, e, f, h, j = codes[g*32+col:(g+1)*32:4]
                v = ((5*h+j)*32+24)//25
                extras |= (v >> 2) << (3*i)
                for n, triple in enumerate((a*25+b*5+c, d*25+e*5+f)):
                    block[g*8+col+4*n] = 2*((triple*128+124)//125) + ((v >> n) & 1)
            raw += block + extras.to_bytes(6, "little") + struct.pack("<e", 0.5)
            values.extend((q-2)*0.5 for q in codes)
    return bytes(raw), values


class IntelMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = str(Path(folder.name) / "host.so")
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-shared", "-fPIC",
                        str(root/"mat_host.c"), "-lm", "-o", lib], check=True, timeout=30)
        cls.host = ct.CDLL(lib)
        cls.host.packed_bytes.argtypes = [U, U]
        cls.host.packed_bytes.restype = ct.c_size_t
        cls.host.t3_scale.argtypes = [U]
        cls.host.t3_scale.restype = F
        cls.host.pack.argtypes = [U, U, U, ct.c_void_p, ct.c_void_p]
        cls.host.pack.restype = None
        cls.host.simulate.argtypes = [ct.POINTER(F), ct.POINTER(U), ct.c_void_p, U]
        cls.host.simulate.restype = None

    def test_geometry_and_scale_grid(self):
        for kind, width in ((0, 0), (8, 31), (64, 65), (66, 17), (67, 128), (68, 127), (123, 512)):
            self.assertEqual(self.host.packed_bytes(kind, width), 0)
        for i in range(256):
            expected = F(2**((i-328)/32)).value if i else 0
            self.assertEqual(self.host.t3_scale(i), expected)

    def check_shape(self, kind, width, routed, per_slot):
        rng = random.Random(165 + kind)
        rows, depth = 3, 2 if routed else 1
        raw, expected = zip(*(fixture(rng, kind, width) for _ in range(rows * depth)))
        stride = self.host.packed_bytes(kind, width)
        n = stride * rows * depth
        buf = ct.create_string_buffer(b"\xff" * (n + 32))
        self.host.pack(kind, width, rows*depth, b"".join(raw), buf)
        self.assertEqual(buf.raw[n:n+32], b"\xff" * 32)
        active = 2 if routed else 0
        selection, mapping = [0, 1, 2, 0], [1, -1, 0]
        x = 16
        inputs = [[rng.randrange(-7, 8)/8 for _ in range(width)] for _ in range(4)]
        y = x + width * 4
        arena = (F * (y + 64))(*selection, *mapping)
        arena[x:y] = sum(inputs, [])
        sentinel = 1.e6
        arena[y:] = [sentinel] * 64
        p = (U * 13)(x, y, width, rows, 2, kind, stride, active, 0, 4, per_slot, depth, 3)
        self.host.simulate(arena, p, buf, 0)
        paired = bytes(arena)
        slots = 4 if routed else 2
        for slot in range(slots):
            expert = mapping[selection[slot]] if routed else 0
            xi = inputs[slot if per_slot or not routed else slot//2]
            for r in range(rows):
                value = arena[y+slot*rows+r]
                if expert < 0:
                    self.assertEqual(value, sentinel)
                else:
                    ref = math.fsum(a*b for a, b in zip(xi, expected[expert*rows+r]))
                    self.assertAlmostEqual(value, ref, delta=2e-5*(1+abs(ref)))
        self.assertTrue(all(v == sentinel for v in arena[y+rows*slots:]))
        if kind == 67:
            p[6] = len(raw[0])
            arena[y:] = [sentinel] * 64
            self.host.simulate(arena, p, b"".join(raw), 1)
            self.assertEqual(bytes(arena), paired)
        if not routed:
            p[4], p[6] = 1, stride
            for token in range(2):
                p[0], p[1] = x + token*width, y + token*rows
                self.host.simulate(arena, p, buf, 0)
            self.assertEqual(bytes(arena), paired)

    def test_dense_paired_and_routed_slots(self):
        for kind, width in ((0, 33), (1, 67), (8, 96), (64, 384), (66, 640),
                            (67, 2048), (68, 384)):
            for routed, per_slot in ((False, False), (True, False), (True, True)):
                with self.subTest(kind=kind, routed=routed, per_slot=per_slot):
                    self.check_shape(kind, width, routed, per_slot)
