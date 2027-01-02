"""Exercise the B3 router's exact dot order and SIMD16 block-read layout."""
from array import array
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "router.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-fPIC", "-shared",
                        str(root / "router_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.host = ct.CDLL(str(lib))
        for name in ("simulate_router3", "simulate_triple", "invalid_router3",
                     "simulate_router_wide", "simulate_serial", "invalid_router_wide"):
            fn = getattr(cls.host, name)
            fn.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32] if name.startswith("invalid") else [ct.c_void_p]*3
            fn.restype = None

    @staticmethod
    def geometry(kind):
        return (ct.c_uint32*32)(12, 12 + 3*2048 + 9, 2048, 256 if kind else 1,
                                 3, kind, 4096 if kind else 8192, 0, 0, 0, 0, 1, 256)

    def test_full_rows_match_triple(self):
        rng = Random(165)
        # Sweep the finite binary16 bit patterns, including both signs of
        # every subnormal, then repeat to fill all 256 rows.
        codes = array("H", (h for h in range(65536) if h & 0x7c00 != 0x7c00))
        half_rows = (codes*9)[:2048*256].tobytes()
        floats = struct.pack("<2048f", *(rng.uniform(-4, 4) for _ in range(2048)))
        for kind, raw in enumerate((floats, half_rows)):
            with self.subTest(kind=kind):
                p = self.geometry(kind)
                x, y, _, rows = p[:4]
                self.assertEqual(len(raw), p[6]*rows)
                arena = (ct.c_float * (y + 3*rows + 13))()
                arena[x:x+6144] = [rng.uniform(-2, 2) for _ in range(6144)]
                arena[y:] = [math.inf]*(len(arena)-y)
                reference = type(arena).from_buffer_copy(arena)
                self.host.simulate_triple(reference, p, raw)
                self.host.simulate_router3(arena, p, raw)
                self.assertTrue(all(map(math.isfinite, arena[y:y+3*rows])))
                self.assertTrue(bytes(arena) == bytes(reference))

    def test_boundary_columns_and_half_subnormals(self):
        p = self.geometry(1)
        x, y, _, rows = p[:4]
        arena = (ct.c_float * (y + 3*rows))()
        raw = bytearray(rows*p[6])
        columns = (0, 127, 2047)
        expected = (2**-24, -1023*2**-24, 65504.0)
        for i, col in enumerate(columns):
            arena[x + i*2048 + col] = 1
            for row in range(rows):
                struct.pack_into("<e", raw, row*p[6]+2*col, (-1)**row * expected[i])
        self.host.simulate_router3(arena, p, bytes(raw))
        for i, value in enumerate(expected):
            self.assertEqual(arena[y+i*rows:y+(i+1)*rows], [value, -value]*(rows//2))

    def test_invalid_shapes_exit_before_loads(self):
        for kind in (0, 1):
            p = self.geometry(kind)
            self.host.invalid_router3(p, p[3], 0)
            self.host.invalid_router3(p, 0, 1)
            for field, value in ((2, 1024), (3, 2), (4, 4), (5, 1-kind), (5, 66),
                                 (6, p[6]-1), (7, 8), (10, 1), (11, 2), (13, 1)):
                with self.subTest(kind=kind, field=field):
                    invalid = type(p).from_buffer_copy(p)
                    invalid[field] = value
                    self.host.invalid_router3(invalid, 0, 0)

    def test_wide_windows_match_serial_and_router3(self):
        rng = Random(248)
        codes = array("H", (h for h in range(65536) if h & 0x7c00 != 0x7c00))
        rng.shuffle(codes)
        half_rows = (codes*9)[:2048*256].tobytes()
        floats = struct.pack("<2048f", *(rng.uniform(-4, 4) for _ in range(2048)))
        for kind, raw in enumerate((floats, half_rows)):
            for batch in (1, 3, 16, 17):
                with self.subTest(kind=kind, batch=batch):
                    p = self.geometry(kind)
                    rows = p[3]
                    x, y = 12 + batch*rows + 9, 12
                    p[0], p[1], p[4] = x, y, batch
                    arena = (ct.c_float * (x + batch*2048))()
                    arena[x:] = [rng.uniform(-2, 2) for _ in range(batch*2048)]
                    # NaN patterns wherever a kernel may write.
                    ct.memset(arena, 0xff, x*ct.sizeof(ct.c_float))
                    reference = type(arena).from_buffer_copy(arena)
                    for t in range(batch):
                        one = type(p).from_buffer_copy(p)
                        one[0], one[1], one[4] = x + t*2048, y + t*rows, 1
                        self.host.simulate_serial(reference, one, raw)
                    self.host.simulate_router_wide(arena, p, raw)
                    self.assertTrue(all(map(math.isfinite, arena[y:y+batch*rows])))
                    self.assertTrue(bytes(arena) == bytes(reference))
                    if batch == 3:
                        ct.memset(reference, 0xff, x*ct.sizeof(ct.c_float))
                        self.host.simulate_router3(reference, p, raw)
                        self.assertTrue(bytes(arena) == bytes(reference))

    def test_wide_invalid_shapes_exit_before_loads(self):
        for kind in (0, 1):
            p = self.geometry(kind)
            p[4] = 16
            self.host.invalid_router_wide(p, p[3], 0)
            self.host.invalid_router_wide(p, 0, 16)
            for field, value in ((2, 1024), (3, 2), (4, 0), (4, 257), (5, 1-kind), (5, 66),
                                 (6, p[6]-1), (7, 8), (10, 1), (11, 2), (13, 1)):
                with self.subTest(kind=kind, field=field):
                    invalid = type(p).from_buffer_copy(p)
                    invalid[field] = value
                    self.host.invalid_router_wide(invalid, 0, 0)
