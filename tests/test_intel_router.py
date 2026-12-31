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
        for name in ("simulate_router3", "simulate_triple", "invalid_router3"):
            fn = getattr(cls.host, name)
            fn.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_uint32] if name == "invalid_router3" else [ct.c_void_p]*3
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
