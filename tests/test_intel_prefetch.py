"""Controls for the kernel that prefetches mixer up beside mixer down."""
import ctypes as ct
from pathlib import Path
from random import Random
import subprocess
import tempfile
import unittest

from test_intel_narrow import u27_rows
from test_intel_planes import fixture

U, F = ct.c_uint32, ct.c_float
LINE, LOADS, SINK_GROUPS, LIMIT = 64, 8, 2048, 16 * 1024 * 1024
UP = 8192 * 164


def groups(size):
    """Line starts 0, 64, ... and one more load for the last byte."""
    return ((size - 1) // LINE + 2 + 16 * LOADS - 1) // (16 * LOADS)


def offsets(size, group, lane):
    """Byte offsets one lane of one group loads, written independently."""
    return [min(LINE * (16 * (LOADS * group + i) + lane), size - 1) for i in range(LOADS)]


def expected(data, count):
    return [sum(data[at] for at in offsets(len(data), g, lane)) for g in range(count) for lane in range(16)]


class PrefetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "prefetch.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-fPIC", "-shared",
                        str(root / "prefetch_host.c"), "-lm", "-o", str(lib)], check=True, timeout=60)
        cls.host = ct.CDLL(str(lib))
        ptr = ct.c_void_p
        for name, args, result in (
                ("simulate_dense3_block", [ptr]*3, None), ("simulate_tile3_planes_block", [ptr]*3, U),
                ("simulate_prefetch", [ptr, ptr, ptr, U], None), ("probe_prefetch", [ptr, U, U, U], None),
                ("prefetch_guarded", [ptr, ptr, ct.c_size_t, U, ptr], ct.c_int)):
            fn = getattr(cls.host, name)
            fn.argtypes, fn.restype = args, result

    @staticmethod
    def params(size):
        return (U*32)(size, groups(size))

    def test_every_line_of_the_matrix_is_loaded_and_nothing_else(self):
        # A matrix may start anywhere in a line. Every line it touches gets
        # a load, and every load is inside the matrix.
        for size in (1, 2, 63, 64, 65, 127, 128, 129, 8063, 8064, 8065, 8127, 8128, 8129, 20000, UP):
            count = groups(size)
            at = {o for g in range(count) for lane in range(16) for o in offsets(size, g, lane)}
            self.assertTrue(0 <= min(at) and max(at) == size - 1)
            for start in (0, 1, 31, 63) if size < UP else (0, 4):
                wanted = set(range(start // LINE, (start + size - 1) // LINE + 1))
                self.assertEqual({(start + o) // LINE for o in at}, wanted)
        self.assertEqual(groups(UP), 165)
        self.assertEqual(groups(LIMIT), SINK_GROUPS + 1)

    def test_loads_and_stores_stay_between_guard_pages(self):
        rng = Random(1660)
        for size in (1, 63, 64, 65, 4095, 4096, 4097, 8064, 8065, 8128, 8129, 12289, 70001, UP):
            with self.subTest(size=size):
                data = rng.randbytes(size)
                count = groups(size)
                p = self.params(size)
                sums = (U * (16*count))()
                self.assertEqual(self.host.prefetch_guarded(p, data, size, count, sums), 1)
                # The sums name the loaded bytes: a wrong address changes one.
                self.assertTrue(list(sums) == expected(data, count))
                # One byte or one sink group less must fault, so the pages guard both ends.
                if size > 1:
                    self.assertEqual(self.host.prefetch_guarded(p, data, size - 1, count, sums), 0)
                if count > 1:
                    self.assertEqual(self.host.prefetch_guarded(p, data, size, count - 1, sums), 0)

    def test_wrong_parameters_touch_neither_buffer(self):
        rng = Random(1661)
        size = 70001
        data = rng.randbytes(size)
        count = groups(size)
        good = self.params(size)
        faults = ((0, 0), (0, LIMIT), (0, LIMIT + 1), (0, 2**32 - 1), (0, size + 16*LOADS*LINE),
                  (0, size - 16*LOADS*LINE), (1, 0), (1, count - 1), (1, count + 1), (1, 2**32 - 1))
        wrote = []
        for field, value in faults:
            bad = type(good).from_buffer_copy(good)
            bad[field] = value
            sink = (U * (16*count + 16))(*[0xdeadbeef] * (16*count + 16))
            self.host.simulate_prefetch(sink, bad, data, count)
            if any(word != 0xdeadbeef for word in sink):
                wrote.append((field, value))
            # The guard precedes every load and store. A miss would crash.
            self.host.probe_prefetch(bad, 0, 0, 0)
        self.assertEqual(wrote, [])
        # The largest size needs one group more than the sink holds.
        self.host.probe_prefetch((U*32)(LIMIT, SINK_GROUPS + 1), 0, 0, 0)
        # Groups outside the grid return at once, in every dimension.
        for x, y, z in ((count, 0, 0), (0, 1, 0), (0, 0, 1), (2**32 - 1, 0, 0)):
            self.host.probe_prefetch(good, x, y, z)
        # The valid launch fills its sink and leaves the words after it.
        sink = (U * (16*count + 16))(*[0xdeadbeef] * (16*count + 16))
        self.host.simulate_prefetch(sink, good, data, count)
        self.assertTrue(sink[:16*count] == expected(data, count))
        self.assertEqual(sink[16*count:], [0xdeadbeef] * 16)

    def test_mixer_pair_is_bitwise_identical_with_the_prefetch(self):
        rng = Random(1662)
        rows = 260
        down = u27_rows(rng, 8192, rows)
        up = fixture(256, 8192)[1]
        self.assertEqual(len(up), UP)
        # The pool of target.c: each matrix starts on a 4 KiB boundary.
        start = (len(down) + 4095) & ~4095
        pool = ct.create_string_buffer(start + UP)
        pool[:len(down)] = down
        pool[start:] = up
        before = bytes(pool)
        base = ct.addressof(pool)
        # Arena: mixer up output, mixer down output, mixer up input, hidden input.
        y_up, y_down = 8, 8 + 3*8192
        x_up = y_down + 3*rows
        x_down = x_up + 3*256
        p_down = (U*32)(x_down, y_down, 8192, rows, 3, 66, 64*82, 0, 0, 0, 0, 1, 256)
        p_up = (U*32)(x_up, y_up, 256, 8192, 3, 66, 164, 0, 0, 0, 0, 1, 256)
        q = self.params(UP)
        count = groups(UP)
        clean = (F * (x_down + 3*8192))()
        ct.memset(clean, 0xff, ct.sizeof(clean))
        clean[x_down:] = [rng.uniform(-4, 4) for _ in range(3*8192)]

        def run(prefetch_at):
            arena = type(clean).from_buffer_copy(clean)
            sink = (U * (16*count + 16))(*[0xdeadbeef] * (16*count + 16))
            for step in range(4):
                if step == prefetch_at:
                    self.host.simulate_prefetch(sink, q, base + start, count)
                if step == 0:
                    self.host.simulate_dense3_block(arena, p_down, base)
                elif step == 1:
                    # Stand-in for the fixed operations between the two mixers.
                    for t in range(3):
                        arena[x_up + 256*t:x_up + 256*(t+1)] = arena[y_down + rows*t:y_down + rows*t + 256]
                elif step == 2:
                    self.assertEqual(self.host.simulate_tile3_planes_block(arena, p_up, base + start), 4096)
            return bytes(arena), list(sink)

        control, untouched = run(None)
        self.assertEqual(untouched, [0xdeadbeef] * (16*count + 16))
        self.assertNotEqual(control, bytes(clean))
        # The device runs the prefetch beside mixer down. Before it, after
        # it or after mixer up, the arena, the pool and the sink are the same.
        want = expected(up, count) + [0xdeadbeef] * 16
        for at in range(4):
            with self.subTest(prefetch_at=at):
                arena, sink = run(at)
                self.assertTrue(arena == control)
                self.assertTrue(sink == want)
        self.assertTrue(bytes(pool) == before)


if __name__ == "__main__":
    unittest.main()
