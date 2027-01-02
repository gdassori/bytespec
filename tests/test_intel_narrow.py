"""Bitwise controls for the block-read kernels of matrices with few rows."""
from array import array
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest

U, F = ct.c_uint32, ct.c_float
DENSE3, DENSE3_BLOCK, ROUTER3, ROUTER3_BLOCK = range(4)
# Signed zeros, subnormals and tiny values keep every sum finite. The large
# values overflow some sums, which must then agree in their Inf or NaN bits.
SMALL = (0.0, -0.0, 2**-149, -2**-149, 2**-127, 2**-126, -2**-126, 1e-30, -1e-30)
LARGE = (1e30, -1e30, 2**127, -(2 - 2**-23) * 2**127)
HALF_EDGES = (0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff)


def inputs(rng, count, large):
    """Mostly ordinary values, with an edge case in about one of eight."""
    edges = SMALL + LARGE if large else SMALL
    return [rng.choice(edges) if rng.randrange(8) == 0 else rng.uniform(-4, 4) for _ in range(count)]


def u27_rows(rng, width, rows):
    """Packed rows: any code bytes, then one finite binary16 scale per block."""
    blocks = width // 128
    raw = bytearray(rng.randbytes(rows * blocks * 82))
    for row in range(rows):
        for b in range(blocks):
            if rng.randrange(4) == 0:
                scale = rng.choice(HALF_EDGES)
            else:
                scale = rng.randrange(0x10000)
                if scale & 0x7c00 == 0x7c00:
                    scale &= 0xbfff
            struct.pack_into("<H", raw, row*blocks*82 + 80*blocks + 2*b, scale)
    return bytes(raw)


class NarrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "narrow.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-fPIC", "-shared",
                        str(root / "narrow_host.c"), "-lm", "-o", str(lib)], check=True, timeout=60)
        cls.host = ct.CDLL(str(lib))
        ptr = ct.c_void_p
        for name, args, result in (
                ("simulate_dense3", [ptr]*3, None), ("simulate_dense3_block", [ptr]*3, None),
                ("simulate_triple", [ptr]*3, None),
                ("simulate_router3", [ptr]*3, None), ("simulate_router3_block", [ptr]*3, None),
                ("count_reads", [U, ptr, ptr, ptr, ptr], U), ("probe_narrow", [U, ptr, U, U], None),
                ("half_widen_mismatches", [], U),
                ("guarded", [U, ptr, ct.c_size_t, ptr, ptr, ct.c_size_t], ct.c_int)):
            fn = getattr(cls.host, name)
            fn.argtypes, fn.restype = args, result

    @staticmethod
    def dense(width, rows):
        # Outputs first, so that the three input vectors end the arena.
        return (U*32)(8 + 3*rows, 8, width, rows, 3, 66, width//128*82, 0, 0, 0, 0, 1, 256)

    @staticmethod
    def router():
        return (U*32)(8 + 3*256, 8, 2048, 256, 3, 1, 4096, 0, 0, 0, 0, 1, 256)

    @staticmethod
    def arena(rng, p, large=False):
        """Inputs at p[0], and NaN patterns wherever a kernel may write."""
        x, width = p[0], p[2]
        data = (F * (x + 3*width))()
        ct.memset(data, 0xff, ct.sizeof(data))
        data[x:] = inputs(rng, 3*width, large)
        return data

    def router_rows(self, rng):
        # Every finite binary16 pattern, with both signs of each subnormal.
        codes = array("H", (h for h in range(65536) if h & 0x7c00 != 0x7c00))
        rows = (codes*9)[:2048*256]
        for i in range(0, len(rows), 97):
            rows[i] = rng.choice(HALF_EDGES)
        return rows.tobytes()

    def test_dense3_block_matches_dense3(self):
        rng = Random(1650)
        # Both mixer down shapes and the shared gate/up shape, then odd row
        # counts for every admitted width. The simulated grid has spare
        # groups beyond the last row.
        for width, rows, large in ((8192, 260, 0), (8192, 256, 0), (2048, 512, 0), (8192, 259, 0),
                                   (4096, 3, 0), (2048, 513, 0), (512, 7, 0), (512, 1, 0),
                                   (8192, 261, 1), (2048, 511, 1), (512, 9, 1)):
            with self.subTest(width=width, rows=rows, large=large):
                p = self.dense(width, rows)
                raw = u27_rows(rng, width, rows)
                control = self.arena(rng, p, large)
                result = type(control).from_buffer_copy(control)
                self.host.simulate_dense3(control, p, raw)
                self.host.simulate_dense3_block(result, p, raw)
                outputs = control[p[1]:p[1] + 3*rows]
                if large:
                    self.assertFalse(all(map(math.isfinite, outputs)))
                else:
                    self.assertTrue(all(map(math.isfinite, outputs)))
                    self.assertGreater(len(set(outputs)), 2*rows)
                self.assertTrue(bytes(control) == bytes(result))
                # Nothing before the outputs or between them and the inputs changed.
                self.assertEqual(bytes(control)[:4*p[1]], b"\xff" * (4*p[1]))

    def test_dense3_block_positions_are_independent(self):
        # A weight of one times a lone input: each position sees only its own vector.
        width, rows = 512, 5
        p = self.dense(width, rows)
        raw = bytearray(rows * 4 * 82)
        for row in range(rows):
            for b in range(4):
                off = row*328 + 80*b
                for lane in range(16):
                    struct.pack_into("<I", raw, off + 4*lane, 0xdddddddd)
                struct.pack_into("<e", raw, row*328 + 320 + 2*b, 1.0)
            # Code 14 is a weight of one, at a different column for each row.
            col = 101*row + 6
            block, lane, j = col // 128, col % 16, col % 128 // 16
            word = 0xdddddddd + (1 << (4*j))
            struct.pack_into("<I", raw, row*328 + 80*block + 4*lane, word)
        for position in range(3):
            data = (F * (p[0] + 3*width))()
            for row in range(rows):
                data[p[0] + position*width + 101*row + 6] = row + 2.5
            self.host.simulate_dense3_block(data, p, bytes(raw))
            expected = [0.0] * (3*rows)
            expected[position*rows:(position+1)*rows] = [row + 2.5 for row in range(rows)]
            self.assertEqual(data[p[1]:p[1] + 3*rows], expected)

    def test_router3_block_matches_router3_and_triple(self):
        rng = Random(1651)
        p = self.router()
        raw = self.router_rows(rng)
        for large in (False, True):
            with self.subTest(large=large):
                control = self.arena(rng, p, large)
                result = type(control).from_buffer_copy(control)
                triple = type(control).from_buffer_copy(control)
                self.host.simulate_router3(control, p, raw)
                self.host.simulate_router3_block(result, p, raw)
                self.host.simulate_triple(triple, p, raw)
                outputs = control[p[1]:p[1] + 3*256]
                self.assertEqual(all(map(math.isfinite, outputs)), not large)
                self.assertGreater(len(set(outputs)), 1 if large else 500)
                self.assertTrue(bytes(control) == bytes(result))
                self.assertTrue(bytes(control) == bytes(triple))

    def test_router3_block_columns_and_subnormals(self):
        p = self.router()
        x, y = p[0], p[1]
        columns = (0, 127, 128, 1919, 2047)
        expected = (2**-24, -1023*2**-24, 2**-14, -0.5, 65504.0)
        for position in range(3):
            for col, value in zip(columns, expected):
                data = (F * (x + 3*2048))()
                raw = bytearray(256*4096)
                data[x + position*2048 + col] = 1
                for row in range(256):
                    struct.pack_into("<e", raw, row*4096 + 2*col, (-1)**row * value)
                self.host.simulate_router3_block(data, p, bytes(raw))
                want = [0.0] * (3*256)
                want[position*256:(position+1)*256] = [value, -value] * 128
                got = data[y:y + 3*256]
                self.assertEqual(struct.pack("<768f", *got), struct.pack("<768f", *want))

    def test_half_widening_matches_every_pattern(self):
        self.assertEqual(self.host.half_widen_mismatches(), 0)

    def test_wrong_shapes_leave_the_output_untouched(self):
        rng = Random(1652)
        cases = (
            (DENSE3_BLOCK, self.host.simulate_dense3_block, self.dense(2048, 6),
             ((2, 256), (2, 1024), (2, 2176), (2, 0), (3, 0), (3, 248321), (4, 2), (4, 4),
              (5, 64), (5, 68), (6, 1308), (6, 1316), (7, 8), (10, 1), (11, 0), (11, 2), (13, 1))),
            (ROUTER3_BLOCK, self.host.simulate_router3_block, self.router(),
             ((2, 1024), (3, 1), (3, 255), (3, 257), (4, 2), (4, 4), (5, 0), (5, 66),
              (6, 4095), (6, 8192), (7, 8), (10, 1), (11, 2), (13, 1))))
        for kernel, simulate, p, faults in cases:
            raw = u27_rows(rng, 2048, 6) if kernel == DENSE3_BLOCK else self.router_rows(rng)
            clean = self.arena(rng, p)
            # Groups beyond the last row or in a second Z layer return at once.
            self.host.probe_narrow(kernel, p, p[3], 0)
            self.host.probe_narrow(kernel, p, 0, 1)
            wrote = []
            for field, value in faults:
                bad = type(p).from_buffer_copy(p)
                bad[field] = value
                if kernel == DENSE3_BLOCK and field == 2:
                    bad[6] = value//128*82
                # A launch over the whole grid writes nothing.
                data = type(clean).from_buffer_copy(clean)
                simulate(data, bad, raw)
                if bytes(data) != bytes(clean):
                    wrote.append((field, value))
            self.assertEqual(wrote, [], f"kernel {kernel} accepted a wrong shape")
            # The guard also precedes every load. A miss here would crash.
            for field, value in faults:
                bad = type(p).from_buffer_copy(p)
                bad[field] = value
                self.host.probe_narrow(kernel, bad, 0, 0)
            # The valid launch does write, so the checks above are not vacuous.
            data = type(clean).from_buffer_copy(clean)
            simulate(data, p, raw)
            self.assertFalse(bytes(data) == bytes(clean))

    def test_reads_stay_inside_the_weights_and_inputs(self):
        rng = Random(1653)
        for kernel, p in ((DENSE3_BLOCK, self.dense(8192, 5)), (DENSE3_BLOCK, self.dense(512, 3)),
                          (DENSE3_BLOCK, self.dense(2048, 2)), (DENSE3, self.dense(2048, 2)),
                          (ROUTER3_BLOCK, self.router()), (ROUTER3, self.router())):
            with self.subTest(kernel=kernel, width=p[2]):
                raw = (self.router_rows(rng) if kernel >= ROUTER3 else u27_rows(rng, p[2], p[3]))
                data = self.arena(rng, p)
                self.assertEqual(self.host.guarded(kernel, data, len(data), p, raw, len(raw)), 1)
                # One byte less must fault, so the pages do guard the end.
                self.assertEqual(self.host.guarded(kernel, data, len(data), p, raw, len(raw) - 4), 0)

    def test_load_counts(self):
        rng = Random(1654)
        wide = U()
        # Per lane and block pair: two code words, two code bytes and twelve
        # four-column activation reads. No eight-word read remains.
        for width, rows in ((8192, 260), (2048, 512), (512, 3)):
            p = self.dense(width, rows)
            data = self.arena(rng, p)
            raw = u27_rows(rng, width, rows)
            pairs = width // 256
            self.assertEqual(self.host.count_reads(DENSE3_BLOCK, data, p, raw, ct.byref(wide)),
                             16 * rows * pairs * 16)
            self.assertEqual(wide.value, 0)
            self.assertEqual(self.host.count_reads(DENSE3, data, p, raw, ct.byref(wide)), 0)
        # Per lane and block: one read of eight binary16 weights and three
        # eight-word activation reads, exactly as many as router3 issues.
        p = self.router()
        data = self.arena(rng, p)
        raw = self.router_rows(rng)
        self.assertEqual(self.host.count_reads(ROUTER3_BLOCK, data, p, raw, ct.byref(wide)), 16*256*16)
        self.assertEqual(wide.value, 16*256*16*3)
        self.assertEqual(self.host.count_reads(ROUTER3, data, p, raw, ct.byref(wide)), 0)
        self.assertEqual(wide.value, 16*256*16*3)


if __name__ == "__main__":
    unittest.main()
