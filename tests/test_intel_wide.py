"""Bitwise controls for the wide prompt projections dense_w8 and dense_w16."""
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest

from test_intel_narrow import inputs, u27_rows

U, F = ct.c_uint32, ct.c_float


class WideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "wide.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-fPIC", "-shared",
                        str(root / "wide_host.c"), "-lm", "-o", str(lib)], check=True, timeout=60)
        cls.host = ct.CDLL(str(lib))
        ptr = ct.c_void_p
        for name, args, result in (
                ("simulate_wide", [U, ptr, ptr, ptr], None), ("simulate_serial", [ptr]*3, None),
                ("simulate_dense3", [ptr]*3, None), ("simulate_triple", [ptr]*3, None),
                ("count_wide_reads", [U, ptr, ptr, ptr, ptr], U), ("probe_wide", [U, ptr, U, U], None),
                ("guarded_wide", [U, ptr, ct.c_size_t, ptr, ptr, ct.c_size_t], ct.c_int)):
            fn = getattr(cls.host, name)
            fn.argtypes, fn.restype = args, result

    @staticmethod
    def dense(width, rows, batch):
        # Outputs first, so that the input vectors end the arena.
        return (U*32)(8 + batch*rows, 8, width, rows, batch, 66, width//128*82, 0, 0, 0, 0, 1, 256)

    @staticmethod
    def arena(rng, p, large=False):
        """Inputs at p[0], and NaN patterns wherever a kernel may write."""
        x, width, batch = p[0], p[2], p[4]
        data = (F * (x + batch*width))()
        ct.memset(data, 0xff, ct.sizeof(data))
        data[x:] = inputs(rng, batch*width, large)
        return data

    def reference(self, clean, p, raw, step):
        """The same window in groups of `step` positions with the existing kernels."""
        width, rows, batch = p[2], p[3], p[4]
        data = type(clean).from_buffer_copy(clean)
        run = self.host.simulate_serial if step == 1 else self.host.simulate_dense3
        for first in range(0, batch, step):
            q = type(p).from_buffer_copy(p)
            q[0], q[1], q[4] = p[0] + first*width, p[1] + first*rows, step
            run(data, q, raw)
        return data

    def test_matches_the_serial_projection_and_dense3(self):
        rng = Random(2480)
        # Mixer down, mixer up, shared gate/up, shared down, SSM output and
        # a short QKV, then odd row counts and overflowing sums.
        for count, width, rows, batch, large in (
                (8, 8192, 260, 24, 0), (16, 8192, 260, 48, 0), (8, 256, 8192, 8, 0),
                (16, 256, 8192, 16, 0), (8, 2048, 512, 24, 0), (16, 2048, 512, 32, 0),
                (8, 512, 2048, 16, 0), (16, 512, 2048, 48, 0), (16, 4096, 37, 16, 0),
                (8, 2048, 129, 48, 0), (16, 2048, 1, 64, 0), (8, 512, 7, 8, 0),
                (8, 8192, 5, 24, 1), (16, 2048, 33, 48, 1), (16, 256, 9, 16, 1)):
            with self.subTest(count=count, width=width, rows=rows, batch=batch, large=large):
                p = self.dense(width, rows, batch)
                raw = u27_rows(rng, width, rows)
                clean = self.arena(rng, p, large)
                result = type(clean).from_buffer_copy(clean)
                self.host.simulate_wide(count, result, p, raw)
                serial = self.reference(clean, p, raw, 1)
                outputs = serial[p[1]:p[1] + batch*rows]
                if large:
                    self.assertFalse(all(map(math.isfinite, outputs)))
                else:
                    self.assertTrue(all(map(math.isfinite, outputs)))
                    self.assertGreater(len(set(outputs)), batch*rows*2//3)
                self.assertTrue(bytes(serial) == bytes(result))
                if batch % 3 == 0:
                    self.assertTrue(bytes(self.reference(clean, p, raw, 3)) == bytes(result))
                # Nothing before the outputs changed, and no input did.
                self.assertEqual(bytes(result)[:4*p[1]], b"\xff" * (4*p[1]))
                self.assertTrue(bytes(result)[4*p[0]:] == bytes(clean)[4*p[0]:])

    def test_both_widths_agree_with_triple(self):
        rng = Random(2481)
        p = self.dense(2048, 64, 48)
        raw = u27_rows(rng, 2048, 64)
        clean = self.arena(rng, p)
        results = []
        for count in (8, 16):
            data = type(clean).from_buffer_copy(clean)
            self.host.simulate_wide(count, data, p, raw)
            results.append(bytes(data))
        triple = type(clean).from_buffer_copy(clean)
        for first in range(0, 48, 3):
            q = type(p).from_buffer_copy(p)
            q[0], q[1], q[4] = p[0] + first*2048, p[1] + first*64, 3
            self.host.simulate_triple(triple, q, raw)
        self.assertTrue(results[0] == results[1] == bytes(triple))

    def test_positions_are_independent(self):
        # A weight of one times a lone input: each position sees only its own vector.
        width, rows, batch = 512, 5, 16
        p = self.dense(width, rows, batch)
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
            struct.pack_into("<I", raw, row*328 + 80*block + 4*lane, 0xdddddddd + (1 << (4*j)))
        for count in (8, 16):
            for position in range(batch):
                data = (F * (p[0] + batch*width))()
                for row in range(rows):
                    data[p[0] + position*width + 101*row + 6] = row + 2.5
                self.host.simulate_wide(count, data, p, bytes(raw))
                expected = [0.0] * (batch*rows)
                expected[position*rows:(position+1)*rows] = [row + 2.5 for row in range(rows)]
                self.assertEqual(data[p[1]:p[1] + batch*rows], expected)

    def test_a_changed_position_changes_only_its_own_outputs(self):
        rng = Random(2482)
        width, rows, batch = 2048, 12, 32
        p = self.dense(width, rows, batch)
        raw = u27_rows(rng, width, rows)
        clean = self.arena(rng, p)
        base = type(clean).from_buffer_copy(clean)
        self.host.simulate_wide(16, base, p, raw)
        for position in (0, 15, 16, 31):
            changed = type(clean).from_buffer_copy(clean)
            for i in range(width):
                changed[p[0] + position*width + i] = rng.uniform(-4, 4)
            self.host.simulate_wide(16, changed, p, raw)
            for t in range(batch):
                a = base[p[1] + t*rows:p[1] + (t+1)*rows]
                b = changed[p[1] + t*rows:p[1] + (t+1)*rows]
                self.assertEqual(a == b, t != position)

    def test_wrong_shapes_leave_the_output_untouched(self):
        rng = Random(2483)
        raw = u27_rows(rng, 2048, 6)
        for count in (8, 16):
            p = self.dense(2048, 6, 48)
            clean = self.arena(rng, p)
            faults = ((2, 1024), (2, 2176), (2, 0), (3, 0), (3, 248321), (4, 0), (4, 3),
                      (4, 47), (4, 49), (4, 48 + count//2), (4, 264), (4, 272), (5, 64), (5, 68),
                      (6, 1308), (6, 1316), (7, 8), (10, 1), (11, 0), (11, 2), (13, 1))
            # Groups beyond the last row or the last positions return at once.
            self.host.probe_wide(count, p, p[3], 0)
            self.host.probe_wide(count, p, 0, 48//count)
            wrote = []
            for field, value in faults:
                bad = type(p).from_buffer_copy(p)
                bad[field] = value
                if field == 2:
                    bad[6] = value//128*82
                # A launch over the whole grid writes nothing.
                data = type(clean).from_buffer_copy(clean)
                self.host.simulate_wide(count, data, bad, raw)
                if bytes(data) != bytes(clean):
                    wrote.append((field, value))
            self.assertEqual(wrote, [], f"dense_w{count} accepted a wrong shape")
            # The guard also precedes every load. A miss here would crash.
            for field, value in faults:
                bad = type(p).from_buffer_copy(p)
                bad[field] = value
                self.host.probe_wide(count, bad, 0, 0)
            # The valid launch does write, so the checks above are not vacuous.
            data = type(clean).from_buffer_copy(clean)
            self.host.simulate_wide(count, data, p, raw)
            self.assertFalse(bytes(data) == bytes(clean))

    def test_reads_stay_inside_the_weights_and_inputs(self):
        rng = Random(2484)
        for count, width, rows, batch in ((8, 8192, 5, 8), (16, 8192, 3, 16), (8, 512, 3, 24),
                                          (16, 2048, 2, 32), (16, 256, 6, 48)):
            with self.subTest(count=count, width=width):
                p = self.dense(width, rows, batch)
                raw = u27_rows(rng, width, rows)
                data = self.arena(rng, p)
                self.assertEqual(self.host.guarded_wide(count, data, len(data), p, raw, len(raw)), 1)
                # Four bytes less must fault, so the pages do guard the end.
                self.assertEqual(self.host.guarded_wide(count, data, len(data), p, raw, len(raw) - 4), 0)

    def test_load_counts(self):
        rng = Random(2485)
        wide = U()
        # Per lane and block: one code word, one code byte, and one
        # eight-word activation read for each position.
        for count, width, rows, batch in ((8, 8192, 260, 24), (16, 2048, 512, 48), (16, 512, 3, 16),
                                          (8, 256, 40, 8)):
            p = self.dense(width, rows, batch)
            data = self.arena(rng, p)
            raw = u27_rows(rng, width, rows)
            blocks = width // 128
            self.assertEqual(self.host.count_wide_reads(count, data, p, raw, ct.byref(wide)),
                             16 * rows * blocks * 2 * (batch // count))
            self.assertEqual(wide.value, 16 * rows * blocks * batch)


if __name__ == "__main__":
    unittest.main()
