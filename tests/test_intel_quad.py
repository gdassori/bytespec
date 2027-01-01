"""Batched projections must match independent serial calls."""
import ctypes as ct
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

from test_intel_mat import F, U, fixture


class QuadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "quad.so"
        subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-shared", "-fPIC",
                        str(root / "mat_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.host = ct.CDLL(str(lib))
        ptr = ct.c_void_p
        for fn, args, result in (
                (cls.host.packed_bytes, [U, U], ct.c_size_t),
                (cls.host.pack, [U, U, U, ptr, ptr], None),
                (cls.host.simulate, [ptr, ptr, ptr, U], None),
                (cls.host.simulate_triple, [ptr, ptr, ptr], None),
                (cls.host.simulate_dense3, [ptr, ptr, ptr], None),
                (cls.host.simulate_tile3, [ptr, ptr, ptr], U),
                (cls.host.simulate_tile3_planes, [ptr]*3, U),
                (cls.host.simulate_tile3_planes_block, [ptr]*3, U),
                (cls.host.repack_planes, [ptr, ptr, U, ct.c_size_t, ct.c_size_t, ct.c_size_t], ct.c_int),
                (cls.host.simulate_tile3_block, [ptr, ptr, ptr], U),
                (cls.host.simulate_tile4, [ptr, ptr, ptr], U),
                (cls.host.simulate_quad, [ptr, ptr, ptr], None),
                (cls.host.simulate_gu, [ptr]*6, None)):
            fn.argtypes, fn.restype = args, result

    def setUp(self):
        self.rng = random.Random(413)

    def packed(self, kind, width, rows):
        if kind in (66, 68):
            scales = (2**-24, -0.125, 0.2, -3.5, -2**-18, 0, 1.1, 17.25)
            raw = b"".join(struct.pack("<e", self.rng.choice(scales)) +
                           self.rng.randbytes(78 if kind == 66 else 106)
                           for _ in range(rows * width // 128))
        else:
            raw = b"".join(fixture(self.rng, kind, width)[0] for _ in range(rows))
        stride = self.host.packed_bytes(kind, width)
        buf = ct.create_string_buffer(rows * stride)
        self.host.pack(kind, width, rows, raw, buf)
        return buf

    def check_output(self, serial, result, start, length):
        self.assertTrue(all(math.isfinite(v) and v != 1.e6 for v in serial[start:start+length]))
        # Includes all input and guard bytes between outputs.
        self.assertTrue(bytes(serial) == bytes(result))

    def test_shared_dense_weight(self):
        rows, x = 5, 11
        for kind, width in ((0, 7), (0, 2048), (1, 35), (1, 2048), (66, 256), (66, 512),
                            (66, 2048), (66, 4096), (66, 8192), (68, 384), (68, 2048)):
            buf = self.packed(kind, width, rows)
            for batch in (2, 3, 4):
                with self.subTest(kind=kind, width=width, batch=batch):
                    y = x + batch*width + 9
                    serial = (F * (y + batch*rows + 16))()
                    serial[x:x+batch*width] = [self.rng.uniform(-1, 1) for _ in range(batch*width)]
                    serial[y:] = [1.e6] * (len(serial)-y)
                    result = type(serial).from_buffer_copy(serial)
                    p = (U*32)(x, y, width, rows, batch, kind, self.host.packed_bytes(kind, width),
                               0, 0, 0, 0, 1, 256)
                    if batch == 2:
                        self.host.simulate(result, p, buf, 0)
                    elif batch == 3:
                        self.host.simulate_triple(result, p, buf)
                    else:
                        self.host.simulate_quad(result, p, buf)
                    for t in range(batch):
                        p[0], p[1], p[4] = x + t*width, y + t*rows, 1
                        self.host.simulate(serial, p, buf, 0)
                    self.check_output(serial, result, y, batch*rows)

    def test_dense3_matches_triple(self):
        # Exercise the full mixer shape, odd grids, one row, more than
        # 512 rows and each supported pair count with distinct scales.
        for width, rows in ((256, 8192), (256, 1), (512, 513), (2048, 5),
                            (2048, 64), (4096, 3), (8192, 260)):
            with self.subTest(width=width, rows=rows):
                buf = self.packed(66, width, rows)
                x, y = 11, 11 + 3*width + 9
                control = (F * (y + 3*rows + 16))()
                control[x:x+3*width] = [self.rng.uniform(-1, 1) for _ in range(3*width)]
                control[y:] = [1.e6] * (len(control)-y)
                result = type(control).from_buffer_copy(control)
                p = (U*32)(x, y, width, rows, 3, 66, self.host.packed_bytes(66, width),
                           0, 0, 0, 0, 1, 256)
                self.host.simulate_triple(control, p, buf)
                self.host.simulate_dense3(result, p, buf)
                self.check_output(control, result, y, 3*rows)

    def test_dense3_guards_before_reads(self):
        for field, value in ((2, 0), (2, 128), (2, 1024), (2, 2049), (2, 8193),
                             (3, 0), (3, 248321), (4, 1), (4, 2), (4, 4),
                             (5, 64), (5, 68), (6, 1311), (7, 8), (13, 1)):
            with self.subTest(field=field, value=value):
                p = (U*32)(0, 6144, 2048, 1, 3, 66, 1312, 0, 0, 0, 0, 1, 256)
                p[field] = value
                if field == 2:
                    p[6] = (value // 128)*82
                self.host.simulate_dense3(None, p, None)

    def test_tile3_matches_triple(self):
        # Include each full 2048-row shape as well as the original mixer,
        # QKV and tail cases with either subgroup handling a final row.
        for width, rows in ((256, 8192), (2048, 12288), (2048, 8193),
                            (256, 8194), (256, 8195), (512, 2048),
                            (2048, 2048), (4096, 2048)):
            with self.subTest(width=width, rows=rows):
                buf = self.packed(66, width, rows)
                x, y = 20, 20 + 3*width + 9
                control = (F * (y + 3*rows + 16))()
                control[x:x+3*width] = [self.rng.uniform(-1, 1) for _ in range(3*width)]
                control[y:] = [1.e6] * (len(control)-y)
                result = type(control).from_buffer_copy(control)
                p = (U*32)(x, y, width, rows, 3, 66, self.host.packed_bytes(66, width),
                           0, 0, 0, 0, 1, 256)
                self.host.simulate_triple(control, p, buf)
                self.assertEqual(self.host.simulate_tile3(result, p, buf), (rows + 1) // 2)
                self.check_output(control, result, y, 3*rows)

    def test_tile3_block_matches_tile3(self):
        # Cover every residue modulo 16 bytes and either subgroup's odd tail.
        for width, rows, x in ((256, 8192, 16), (2048, 12288, 17), (2048, 8193, 18),
                               (256, 8194, 19), (256, 8195, 17), (2048, 8195, 19)):
            with self.subTest(width=width, rows=rows, x=x):
                buf = self.packed(66, width, rows)
                y = x + 3*width + 9
                control = (F * (y + 3*rows + 16))()
                ct.memset(control, 0xff, ct.sizeof(control))
                control[x:x+3*width] = [self.rng.uniform(-1, 1) for _ in range(3*width)]
                result = type(control).from_buffer_copy(control)
                p = (U*32)(x, y, width, rows, 3, 66, self.host.packed_bytes(66, width),
                           0, 0, 0, 0, 1, 256)
                self.assertEqual(self.host.simulate_tile3(control, p, buf), (rows+1)//2)
                self.assertEqual(self.host.simulate_tile3_block(result, p, buf), (rows+1)//2)
                self.check_output(control, result, y, 3*rows)

    def test_planar_activation_reads(self):
        for width, rows, x in ((2048, 12288, 17), (256, 8192, 18), (256, 8195, 19)):
            with self.subTest(width=width, rows=rows):
                weights = self.packed(66, width, rows)
                planes = ct.create_string_buffer(len(weights))
                self.assertEqual(self.host.repack_planes(weights, planes, width, rows, 0, rows), 1)
                y = x + 3*width + 9
                control = (F * (y + 3*rows + 16))()
                ct.memset(control, 0xff, ct.sizeof(control))
                control[x:x+3*width] = [self.rng.uniform(-1, 1) for _ in range(3*width)]
                result = type(control).from_buffer_copy(control)
                p = (U*32)(x, y, width, rows, 3, 66, self.host.packed_bytes(66, width),
                           0, 0, 0, 0, 1, 256)
                self.assertEqual(self.host.simulate_tile3_planes(control, p, planes), (rows+1)//2)
                self.assertEqual(self.host.simulate_tile3_planes_block(result, p, planes), (rows+1)//2)
                self.check_output(control, result, y, 3*rows)
                p[4] = 4
                self.assertEqual(self.host.simulate_tile3_planes_block(None, p, None), 0)

    def test_tile3_block_rejects_medium_projections(self):
        for width in (512, 2048, 4096):
            p = (U*32)(0, 3*width, width, 2048, 3, 66, self.host.packed_bytes(66, width),
                       0, 0, 0, 0, 1, 256)
            self.assertEqual(self.host.simulate_tile3_block(None, p, None), 0)

    def test_tile3_guards_before_reads(self):
        for width, rows in ((256, 2048), (8192, 2048), (512, 2047), (512, 2049),
                            (2048, 2047), (2048, 2049), (4096, 2047), (4096, 2049)):
            with self.subTest(width=width, rows=rows):
                p = (U*32)(0, 3*width, width, rows, 3, 66, self.host.packed_bytes(66, width),
                           0, 0, 0, 0, 1, 256)
                self.assertEqual(self.host.simulate_tile3(None, p, None), 0)
                self.assertEqual(self.host.simulate_tile3_block(None, p, None), 0)
        for field, value in ((2, 512), (2, 4096), (3, 0), (3, 8191), (3, 248321),
                             (4, 2), (4, 4), (5, 68), (6, 163), (7, 8), (10, 1),
                             (11, 0), (11, 2), (13, 1)):
            with self.subTest(field=field, value=value):
                p = (U*32)(0, 768, 256, 8192, 3, 66, 164, 0, 0, 0, 0, 1, 256)
                p[field] = value
                if field == 2:
                    p[6] = self.host.packed_bytes(66, value)
                self.assertEqual(self.host.simulate_tile3(None, p, None), 0)
                self.assertEqual(self.host.simulate_tile3_block(None, p, None), 0)

    def test_tile4_matches_quad(self):
        for width, rows in ((256, 8192), (256, 8193), (256, 8194), (256, 8195),
                            (2048, 8193)):
            with self.subTest(width=width, rows=rows):
                buf = self.packed(66, width, rows)
                x, y = 20, 20 + 4*width + 9
                control = (F * (y + 4*rows + 16))()
                control[x:x+4*width] = [self.rng.uniform(-1, 1) for _ in range(4*width)]
                control[y:] = [1.e6] * (len(control)-y)
                result = type(control).from_buffer_copy(control)
                p = (U*32)(x, y, width, rows, 4, 66, self.host.packed_bytes(66, width),
                           0, 0, 0, 0, 1, 256)
                self.host.simulate_quad(control, p, buf)
                self.assertEqual(self.host.simulate_tile4(result, p, buf), (rows+1)//2)
                self.check_output(control, result, y, 4*rows)

    def test_tile4_guards_before_reads(self):
        for field, value in ((2, 0), (2, 512), (2, 4096), (3, 0), (3, 8191), (3, 248321),
                             (4, 2), (4, 3), (5, 68), (6, 163), (7, 8), (10, 1),
                             (11, 0), (11, 2), (13, 1)):
            with self.subTest(field=field, value=value):
                p = (U*32)(0, 1024, 256, 8192, 4, 66, 164, 0, 0, 0, 0, 1, 256)
                p[field] = value
                if field == 2:
                    p[6] = self.host.packed_bytes(66, value) if value else 0
                self.assertEqual(self.host.simulate_tile4(None, p, None), 0)

    def test_all_32_routed_slots(self):
        rows, width, experts, k = 3, 2048, 11, 8
        selection = [i for _ in range(4) for i in self.rng.sample(range(experts), k)]
        lo, hi, down_map = 32, 32+experts, 32+2*experts
        low = [4, -1, 3, -1, 2, -1, 1, -1, 0, -1, -1]
        high = [-1, 3, -1, 1, -1, 0, -1, 2, -1, 5, 4]
        down = self.rng.sample(range(experts), experts)
        x = 80
        gate = x + 4*width + 3
        up = gate + 32*rows + 9
        slot_x = up + 32*rows + 7
        out = slot_x + 32*512 + 5
        serial = (F * (out + 32*rows + 15))(*selection, *low, *high, *down)
        serial[x:] = [1.e6] * (len(serial)-x)
        for start, length in ((x, 4*width), (slot_x, 32*512)):
            serial[start:start+length] = [self.rng.uniform(-1, 1) for _ in range(length)]
        result = type(serial).from_buffer_copy(serial)
        weights = [self.packed(kind, width, rows*depth)
                   for kind, depth in ((67, 5), (64, 6), (67, 5), (64, 6))]
        p = (U*32)(x, gate, width, rows, 4, 67, self.host.packed_bytes(67, width),
                   k, 0, lo, 0, 5, experts, hi, self.host.packed_bytes(64, width), 6, up)
        self.host.simulate_gu(result, p, *weights)
        down_weights = self.packed(64, 512, rows*experts)
        q = (U*32)(slot_x, out, 512, rows, 4, 64, self.host.packed_bytes(64, 512),
                   k, 0, down_map, 1, experts, experts)
        self.host.simulate(result, q, down_weights, 0)
        for t in range(4):
            p[0], p[1], p[16] = x + t*width, gate + t*k*rows, up + t*k*rows
            q[0], q[1] = slot_x + t*k*512, out + t*k*rows
            p[4] = q[4] = 1
            p[8] = q[8] = t*k
            self.host.simulate_gu(serial, p, *weights)
            self.host.simulate(serial, q, down_weights, 0)
        for offset in (gate, up, out):
            self.check_output(serial, result, offset, 32*rows)

    def test_triple_and_quad_guards(self):
        for batch, simulate in ((3, self.host.simulate_triple), (4, self.host.simulate_quad)):
            for field, value in ((2, 0), (2, 127), (4, 1), (4, 2), (4, 4 if batch == 3 else 3),
                                 (5, 64), (5, 67), (7, 8), (13, 1)):
                with self.subTest(batch=batch, field=field, value=value):
                    p = (U*32)(0, 1024, 256, 1, batch, 66, 164, 0, 0, 0, 0, 1, 256)
                    p[field] = value
                    arena = (F*1028)()
                    arena[1024:] = [1.e6]*4
                    simulate(arena, p, bytes(164))
                    self.assertEqual(arena[1024:], [1.e6]*4)
