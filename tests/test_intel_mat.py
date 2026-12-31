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
        cls.host.simulate_u27.argtypes = cls.host.simulate.argtypes
        cls.host.simulate_u27.restype = None
        cls.host.simulate_gu.argtypes = [ct.POINTER(F), ct.POINTER(U)] + [ct.c_void_p]*4
        cls.host.simulate_gu.restype = None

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
        p = (U * 32)(x, y, width, rows, 2, kind, stride, active, 0, 4, per_slot, depth, 3)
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

    def test_single_u27_bitwise_against_mat66(self):
        rng = random.Random(66128)
        for width, rows in ((256, 5), (512, 7), (2048, 9), (4096, 3), (8192, 5)):
            # Vary the scale even within a block pair. Include binary16
            # subnormals and enough dynamic range to expose reassociation.
            scales = (2**-24, -0.125, 0.2, -3.5, -2**-18, 0, 1.1, 17.25)
            raw = b"".join(struct.pack("<e", rng.choice(scales)) + rng.randbytes(78)
                           for _ in range(rows * width // 128))
            size = self.host.packed_bytes(66, width)
            buf = ct.create_string_buffer(size*rows)
            self.host.pack(66, width, rows, raw, buf)
            values = [rng.uniform(-1, 1) for _ in range(width)]
            values[:4] = [2**-24, -2**-23, 0, -0.]
            half = struct.pack(f"<{width}e", *values)
            expanded = struct.unpack(f"<{width}e", half)
            x, y = 5, width + 17
            initial = (F * (y + rows + 32))()
            initial[:] = [1.e6] * len(initial)
            for padding in (0, 12):
                weights = b"".join(buf.raw[i:i+size] + b"\xff"*padding
                                   for i in range(0, rows*size, size))
                p = (U * 32)(x, y, width, rows, 1, 66, size+padding, 0, 0, 0, 0, 1, 256)
                for packed in (0, 1):
                    reference = type(initial).from_buffer_copy(initial)
                    reference[x:x+width] = expanded if packed else values
                    p[13] = 0
                    self.host.simulate(reference, p, weights, 0)
                    self.assertTrue(all(math.isfinite(v) and v != 1.e6 for v in reference[y:y+rows]))
                    p[13] = packed
                    for wide in (0, 1) if width in (2048, 8192) else (0,):
                        with self.subTest(width=width, rows=rows, padding=padding, packed=packed, wide=wide):
                            result = type(initial).from_buffer_copy(initial)
                            if packed:
                                ct.memmove(ct.byref(result, 4*x), half, len(half))
                            else:
                                result[x:x+width] = values
                            expected = type(initial).from_buffer_copy(result)
                            expected[y:y+rows] = reference[y:y+rows]
                            self.host.simulate_u27(result, p, weights, wide)
                            self.assertEqual(bytes(result), bytes(expected))

    def test_single_u27_guards(self):
        for wide in (0, 1):
            for field, value in ((2, 128), (4, 2), (5, 67), (7, 8), (13, 2)):
                p = (U * 32)(0, 2048, 2048, 1, 1, 66, 1312, 0, 0, 0, 0, 1, 256)
                p[field] = value
                arena = (F * 2050)()
                arena[2048] = 1
                self.host.simulate_u27(arena, p, bytes(1312), wide)
                self.assertEqual(arena[2048], 1)

    def test_route_gu_matches_four_split_projections_bitwise(self):
        for width in (512, 2048):
            rng = random.Random(101 + width)
            rows, active = 3, 4
            selection = [2, 3, 1, 0, 4, 0, 3, 2]
            low_map, high_map = [2, -1, 0, -1, 1], [-1, 1, -1, 0, -1]
            lo, hi = len(selection), len(selection) + len(low_map)
            x = 32
            gate = x + 2*width + 7
            up = gate + rows*len(selection) + 5
            sentinel = 1.e6
            arena = (F * (up + rows*len(selection) + 16))(*selection, *low_map, *high_map)
            arena[x:x+2*width] = [rng.uniform(-1, 1) for _ in range(2*width)]
            arena[x+2*width:] = [sentinel] * (len(arena)-x-2*width)

            def packed(kind, depth):
                # Unequal scales across projections catch accidental reuse.
                raw = bytearray()
                for _ in range(rows * depth):
                    raw.extend(fixture(rng, kind, width)[0])
                if kind == 67:
                    for i in range(0, len(raw), 108):
                        raw[i:i+4] = rng.randbytes(4)
                else:
                    for i in range(38, len(raw), 40):
                        struct.pack_into("<e", raw, i, rng.choice([2**-24, -0.1, 0.5, 0.375]))
                buf = ct.create_string_buffer(rows * depth * self.host.packed_bytes(kind, width))
                self.host.pack(kind, width, rows*depth, bytes(raw), buf)
                return buf

            weights = [packed(67, 3), packed(64, 2), packed(67, 3), packed(64, 2)]
            ls, hs = (self.host.packed_bytes(kind, width) for kind in (67, 64))
            for batch in (1, 2):
                with self.subTest(width=width, batch=batch):
                    p = (U * 32)(x, gate, width, rows, batch, 67, ls, active, 0, lo, 0,
                                 3, len(low_map), hi, hs, 2, up)
                    split = type(arena).from_buffer_copy(arena)
                    fused = type(arena).from_buffer_copy(arena)
                    for i, buf in enumerate(weights):
                        q = (U * 32)(*p[:13])
                        if i >= 2:
                            q[1] = up
                        if i % 2:
                            q[5], q[6], q[9], q[11] = 64, hs, hi, 2
                        self.host.simulate(split, q, buf, 0)
                    self.host.simulate_gu(fused, p, *weights)
                    self.assertEqual(bytes(fused), bytes(split))
                    for out in (gate, up):
                        self.assertNotIn(sentinel, fused[out:out+batch*active*rows])
                        self.assertEqual(fused[out+batch*active*rows], sentinel)

            invalid = type(arena).from_buffer_copy(arena)
            invalid[:8] = [-1, 5, 1.5, math.nan, 0, 1, 2, 3]
            invalid[lo:lo+4] = [3, -1, 0.5, -1]
            invalid[hi:hi+4] = [-1, 2, -1, -1]
            before = bytes(invalid)
            self.host.simulate_gu(invalid, p, *weights)
            self.assertEqual(bytes(invalid), before)
