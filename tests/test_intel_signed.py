"""Lossless U27 lane recoding and bitwise B3 projection controls."""
import ctypes as ct
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

from test_intel_mat import F, U


class SignedU27Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "signed.so"
        subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-shared", "-fPIC",
                        str(root / "mat_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.host = ct.CDLL(str(lib))
        ptr = ct.c_void_p
        for fn, args, result in (
                (cls.host.pack, [U, U, U, ptr, ptr], None),
                (cls.host.repack_signed, [ptr, ptr, U, ct.c_size_t], ct.c_int),
                (cls.host.repack_planes, [ptr, ptr, U, ct.c_size_t, ct.c_size_t, ct.c_size_t], ct.c_int),
                (cls.host.simulate_tile3_planes, [ptr]*3, U),
                (cls.host.simulate_tile3_qkv, [ptr]*3, U),
                (cls.host.simulate_tile3_mixer, [ptr]*3, U),
                (cls.host.unpack_signed_lane, [U, U, ptr], None),
                (cls.host.simulate_dense3, [ptr]*3, None),
                (cls.host.simulate_dense3_signed, [ptr]*3, None),
                (cls.host.simulate_tile3, [ptr]*3, U),
                (cls.host.simulate_tile3_signed, [ptr]*3, U)):
            fn.argtypes, fn.restype = args, result

    def test_all_neighbor_codes_and_split_digit(self):
        # Alternate a and b so every adjacent pair, including fields 5/6
        # and 6/7 across the dword boundary, covers all 27**2 values.
        rows, stride = 46, 84
        original = bytearray(rows * stride)
        expected = bytearray(rows * stride)
        for row in range(rows):
            off = row * stride
            # One block per row also checks padding and opaque scale bits.
            original[off+80:off+84] = expected[off+80:off+84] = bytes([row, 0xfe, 0xac, 0x53])
            for lane in range(16):
                a, b = divmod((16*row + lane) % (27**2), 27)
                codes = (a, b) * 4
                lo = sum((v & 15) << (4*j) for j, v in enumerate(codes))
                hi = sum((v >> 4) << j for j, v in enumerate(codes))
                bits = sum(((v-13) & 31) << (5*j) for j, v in enumerate(codes))
                struct.pack_into("<I", original, off + 4*lane, lo)
                original[off+64+lane] = hi
                struct.pack_into("<I", expected, off + 4*lane, bits & 0xffffffff)
                expected[off+64+lane] = bits >> 32
                digits = (F*8)()
                self.host.unpack_signed_lane(bits & 0xffffffff, bits >> 32, digits)
                self.assertEqual(list(digits), [v-13 for v in codes])
        source = ct.create_string_buffer(bytes(original), len(original))
        dest = ct.create_string_buffer(b"!" * (len(original)+2))
        self.assertEqual(self.host.repack_signed(source, ct.byref(dest, 1), 128, rows), 1)
        self.assertEqual(bytes(source), original)
        self.assertEqual(bytes(dest), b"!" + expected + b"!\0")

    def test_reject_bad_codes_and_spans(self):
        src, dst = ct.create_string_buffer(328), ct.create_string_buffer(328)
        for args in ((None, dst, 256, 2), (src, None, 256, 2), (src, dst, 0, 2),
                     (src, dst, 255, 2), (src, dst, 256, 0), (src, dst, 256, ct.c_size_t(-1)),
                     (src, src, 256, 2), (src, ct.byref(src, 1), 256, 1),
                     (ct.byref(src, 1), src, 256, 1)):
            self.assertEqual(self.host.repack_signed(*args), 0)
        # Put the invalid code in the last lane of the last block and row.
        block = 164 + 80
        for j in range(8):
            for code in range(27, 32):
                struct.pack_into("<I", src, block + 60, (code & 15) << (4*j))
                src[block+79] = 1 << j
                self.assertEqual(self.host.repack_signed(src, dst, 256, 2), 0)

    def check_projection(self, width, rows, tiled):
        rng = random.Random(width*rows + rows)
        stride = width//128 * 82
        original = ct.create_string_buffer(rows*stride)
        signed = ct.create_string_buffer(rows*stride)
        # Repeat a prime number of seed rows for large grids to bound raw
        # fixture generation while cycling the weights across both subgroups.
        count = min(rows, 127)
        scales = (0., -0., 2**-24, -2**-18, 0.23, -3.5, 17.25, 65504.)
        raw = b"".join(struct.pack("<e", rng.choice(scales)) + rng.randbytes(78)
                       for _ in range(count*width//128))
        self.host.pack(66, width, count, raw, original)
        for start in range(count, rows, count):
            ct.memmove(ct.byref(original, start*stride), original, min(count, rows-start)*stride)
        self.assertEqual(self.host.repack_signed(original, signed, width, rows), 1)
        x, y = 11, 11 + 3*width + 9
        p = (U*32)(x, y, width, rows, 3, 66, stride, 0, 0, 0, 0, 1, 256)
        control = (F * (y + 3*rows + 16))()
        ct.memset(control, 0xff, ct.sizeof(control))
        control[x:x+3*width] = [rng.uniform(-1, 1) for _ in range(3*width)]
        result = type(control).from_buffer_copy(control)
        if tiled and width in (256, 2048) and rows >= 8192:
            planar = type(control).from_buffer_copy(control)
            self.assertEqual(self.host.repack_planes(original, signed, width, rows, 0, rows), 1)
            self.assertEqual(self.host.simulate_tile3_planes(planar, p, signed), (rows+1)//2)
            for dims, fn in (((2048, 12288), self.host.simulate_tile3_qkv),
                             ((256, 8192), self.host.simulate_tile3_mixer)):
                if (width, rows) == dims:
                    fixed = type(control).from_buffer_copy(control)
                    self.assertEqual(fn(fixed, p, signed), rows//2)
                    self.assertEqual(bytes(fixed), bytes(planar))
                else:
                    self.assertEqual(fn(None, p, None), 0)
            self.assertEqual(self.host.repack_signed(original, signed, width, rows), 1)
        else:
            planar = None
        if tiled:
            self.assertEqual(self.host.simulate_tile3(control, p, original), (rows+1)//2)
            self.assertEqual(self.host.simulate_tile3_signed(result, p, signed), (rows+1)//2)
        else:
            self.host.simulate_dense3(control, p, original)
            self.host.simulate_dense3_signed(result, p, signed)
        self.assertTrue(all(math.isfinite(control[i]) for i in range(y, y+3*rows)))
        self.assertTrue(bytes(control) == bytes(result))
        if planar is not None:
            self.assertTrue(bytes(control) == bytes(planar))

    def test_dense3_signed(self):
        for width, rows in ((256, 1), (512, 2048), (2048, 64), (2048, 512),
                            (2048, 2048), (4096, 2048), (8192, 260)):
            with self.subTest(width=width, rows=rows):
                self.check_projection(width, rows, False)

    def test_tile3_signed(self):
        # Both possible single-row tails must use the signed dense fallback.
        for width, rows in ((256, 8192), (256, 8193), (256, 8194), (256, 8195),
                            (2048, 8192), (2048, 12288), (2048, 8193),
                            (512, 2048), (2048, 2048), (4096, 2048)):
            with self.subTest(width=width, rows=rows):
                self.check_projection(width, rows, True)

    def test_guards_precede_loads(self):
        common = ((2, 0), (2, 128), (2, 1024), (2, 8193), (3, 0), (3, 248321),
                  (4, 2), (4, 4), (5, 68), (6, 163), (7, 8), (13, 1))
        tile_only = ((2, 512), (2, 4096), (3, 8191), (10, 1), (11, 0), (11, 2))
        for field, value in common + tile_only:
            with self.subTest(field=field, value=value):
                p = (U*32)(0, 768, 256, 8192, 3, 66, 164, 0, 0, 0, 0, 1, 256)
                p[field] = value
                if field == 2:
                    p[6] = (value//128)*82
                if (field, value) in common:
                    self.host.simulate_dense3_signed(None, p, None)
                self.assertEqual(self.host.simulate_tile3_signed(None, p, None), 0)
                self.assertEqual(self.host.simulate_tile3_planes(None, p, None), 0)

    def test_fixed_plane_guards(self):
        for width, rows, fn in ((2048, 12288, self.host.simulate_tile3_qkv),
                                (256, 8192, self.host.simulate_tile3_mixer)):
            stride = width//128*82
            for field, value in ((2, width//2), (3, rows-1), (3, rows+1),
                                 (4, 2), (4, 4), (5, 67), (6, stride-1), (7, 8),
                                 (10, 1), (11, 0), (11, 2), (13, 1)):
                with self.subTest(width=width, field=field, value=value):
                    p = (U*32)(0, 3*width, width, rows, 3, 66, stride, 0, 0, 0, 0, 1, 256)
                    p[field] = value
                    self.assertEqual(fn(None, p, None), 0)
