"""Bitwise controls for the processor twins of dense3 and of the ternary gate/up dot (GUI-165)."""
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest

from test_intel_narrow import TINY, inputs, u27_rows

U, F = ct.c_uint32, ct.c_float
SERIAL, TREE = 0, 1
ROOT = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
FLAGS = {"avx2", "fma"} <= set(next(
    (line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")), "").split())


def build(folder, fault=0):
    lib = Path(folder) / f"cpu_split{fault}.so"
    if not lib.exists():
        # A faulty build is compiled without optimization, which is quicker.
        subprocess.run(["cc", "-std=c11", "-O0" if fault else "-O2", "-Wall", "-Wextra", "-Werror",
                        "-Wno-attributes", "-Wno-unknown-pragmas", "-fno-strict-aliasing",
                        "-ffp-contract=off", "-fPIC", "-shared", f"-DBS_CPU_FAULT={fault}",
                        str(ROOT / "cpu_split_host.c"), "-lm", "-o", str(lib)], check=True, timeout=60)
    host = ct.CDLL(str(lib))
    ptr = ct.c_void_p
    for name, args, result in (
            ("simulate_dense3", [ptr]*3, None), ("simulate_dense3_signed", [ptr]*3, None),
            ("repack_signed", [ptr, ptr, U, ct.c_size_t], ct.c_int),
            ("cpu_dense3", [ptr, ptr, ptr, U, U, ct.c_int, ct.c_int], ct.c_int),
            ("dense3_lanes", [ptr, ptr, ptr, U, ptr], None), ("gu_row", [ptr, ptr, ptr, U, ptr, ptr], None),
            ("cpu_gu_row", [ptr, ptr, ptr, U, ct.c_int, ptr], None)):
        fn = getattr(host, name)
        fn.argtypes, fn.restype = args, result
    return host


def f32(value):
    """Round a double to binary32. The sum of two binary32 values rounds once."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def tree(lanes):
    """Fold the upper half of the lanes onto the lower half until one is left."""
    v = list(lanes)
    while len(v) > 1:
        n = len(v) // 2
        v = [f32(v[i] + v[i + n]) for i in range(n)]
    return v[0]


def bits(values):
    return struct.pack(f"<{len(values)}f", *values)


@unittest.skipUnless(FLAGS, "needs AVX2 and FMA")
class CpuSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = folder.name
        cls.host = build(folder.name)

    @staticmethod
    def dense(width, rows):
        return (U*32)(8 + 3*rows, 8, width, rows, 3, 66, width//128*82, 0, 0, 0, 0, 1, 256)

    @staticmethod
    def arena(rng, p, large=False, tiny=False):
        x, width = p[0], p[2]
        data = (F * (x + 3*width))()
        ct.memset(data, 0xff, ct.sizeof(data))
        data[x:] = [rng.choice(TINY) for _ in range(3*width)] if tiny else inputs(rng, 3*width, large)
        return data

    def split(self, host, clean, p, raw, cut, signed5=0):
        """The GPU kernel on rows below `cut`, the processor on the rest, in one arena."""
        rows = p[3]
        data = type(clean).from_buffer_copy(clean)
        q = type(p).from_buffer_copy(p)
        q[3] = cut
        # dense3 stores position t at p[1] + t*rows, so run it with the full
        # row count and keep only its first rows.
        whole = type(clean).from_buffer_copy(clean)
        (host.simulate_dense3_signed if signed5 else host.simulate_dense3)(whole, p, raw)
        for t in range(3):
            data[p[1] + t*rows:p[1] + t*rows + cut] = whole[p[1] + t*rows:p[1] + t*rows + cut]
        self.assertEqual(host.cpu_dense3(data, p, raw, cut, rows, signed5, SERIAL), 1)
        return whole, data

    def test_any_row_split_matches_dense3(self):
        rng = Random(1651)
        # Mixer down, mixer up, shared gate/up, shared down, SSM output and a
        # short QKV, then overflowing and subnormal sums.
        for width, rows, cut, large, tiny in (
                (8192, 260, 0, 0, 0), (8192, 260, 173, 0, 0), (256, 1030, 517, 0, 0),
                (2048, 512, 1, 0, 0), (512, 600, 599, 0, 0), (4096, 37, 12, 0, 0),
                (2048, 129, 64, 0, 0), (8192, 5, 2, 1, 0), (2048, 33, 0, 1, 0), (256, 9, 3, 1, 0),
                (2048, 40, 0, 0, 1), (256, 300, 100, 0, 1)):
            with self.subTest(width=width, rows=rows, cut=cut, large=large, tiny=tiny):
                p = self.dense(width, rows)
                raw = bytearray(u27_rows(rng, width, rows))
                if tiny:
                    # Scales below two, so that some sums stay subnormal.
                    for row in range(rows):
                        for b in range(width//128):
                            raw[row*p[6] + 80*(width//128) + 2*b + 1] &= 0xbf
                raw = bytes(raw)
                clean = self.arena(rng, p, large, tiny)
                whole, data = self.split(self.host, clean, p, raw, cut)
                outputs = whole[p[1]:p[1] + 3*rows]
                if large:
                    self.assertFalse(all(map(math.isfinite, outputs)))
                elif tiny:
                    self.assertTrue(any(0 < abs(v) < 2**-126 for v in outputs))
                else:
                    self.assertGreater(len(set(outputs)), 3*rows*2//3)
                self.assertTrue(bytes(whole) == bytes(data))

    def test_signed_layout_matches_dense3_signed(self):
        rng = Random(1655)
        for width, rows, cut, large in ((8192, 9, 4, 0), (256, 300, 0, 0), (2048, 64, 63, 0), (512, 40, 7, 1)):
            with self.subTest(width=width, rows=rows, cut=cut, large=large):
                p = self.dense(width, rows)
                raw = bytearray(u27_rows(rng, width, rows))
                # The signed layout holds the 27 codes of a real matrix only.
                for row in range(rows):
                    for b in range(width//128):
                        off = row*p[6] + 80*b
                        for lane in range(16):
                            codes = [rng.randrange(27) for _ in range(8)]
                            struct.pack_into("<I", raw, off + 4*lane, sum((v & 15) << (4*j) for j, v in enumerate(codes)))
                            raw[off + 64 + lane] = sum((v >> 4) << j for j, v in enumerate(codes))
                raw = bytes(raw)
                signed = ct.create_string_buffer(len(raw))
                self.assertEqual(self.host.repack_signed(raw, signed, width, rows), 1)
                clean = self.arena(rng, p, large)
                whole, data = self.split(self.host, clean, p, signed, cut, 1)
                self.assertTrue(bytes(whole) == bytes(data))
                # And both layouts give the floats of the original one.
                plain, same = self.split(self.host, clean, p, raw, cut)
                self.assertTrue(bytes(plain) == bytes(same) == bytes(data))

    def test_tree_order_folds_the_kernel_lane_sums(self):
        rng = Random(1652)
        p = self.dense(2048, 24)
        raw = u27_rows(rng, 2048, 24)
        clean = self.arena(rng, p)
        data = type(clean).from_buffer_copy(clean)
        self.assertEqual(self.host.cpu_dense3(data, p, raw, 0, 24, 0, TREE), 1)
        serial = type(clean).from_buffer_copy(clean)
        self.host.cpu_dense3(serial, p, raw, 0, 24, 0, SERIAL)
        lanes = (F*48)()
        differ = 0
        for row in range(24):
            self.host.dense3_lanes(type(clean).from_buffer_copy(clean), p, raw, row, lanes)
            for t in range(3):
                got = data[p[1] + t*24 + row]
                self.assertEqual(bits([got]), bits([tree(lanes[16*t:16*t + 16])]))
                differ += bits([got]) != bits([serial[p[1] + t*24 + row]])
        # The two candidate orders are distinguishable on ordinary inputs.
        self.assertGreater(differ, 24)

    def test_rejects_what_dense3_rejects(self):
        p = self.dense(2048, 8)
        for index, value in ((2, 1024), (4, 4), (5, 64), (6, 16*82 + 4), (7, 1), (13, 1), (3, 248321)):
            q = type(p).from_buffer_copy(p)
            q[index] = value
            self.assertEqual(self.host.cpu_dense3(None, q, None, 0, 1, 0, SERIAL), 0)
        self.assertEqual(self.host.cpu_dense3(None, p, None, 2, 9, 1, SERIAL), 0)

    def test_faults_are_caught(self):
        rng = Random(1653)
        p = self.dense(2048, 64)
        raw = u27_rows(rng, 2048, 64)
        clean = self.arena(rng, p)
        for fault in (1, 2):
            with self.subTest(fault=fault):
                host = build(self.folder, fault)
                whole, data = self.split(host, clean, p, raw, 0)
                self.assertFalse(bytes(whole) == bytes(data))

    def test_ternary_gate_up_row(self):
        rng = Random(1654)
        for trial in range(64):
            tiny = trial % 8 == 7
            x = (F*2048)(*([rng.choice(TINY) for _ in range(2048)] if tiny else inputs(rng, 2048, trial % 8 == 6)))
            # Any code bytes: a weight field of three decodes to two in both.
            gate, up = rng.randbytes(16*33), rng.randbytes(16*33)
            want, got, tree_got, lanes = (F*2)(), (F*2)(), (F*2)(), (F*32)()
            self.host.gu_row(x, gate, up, 16, want, lanes)
            self.host.cpu_gu_row(x, gate, up, 16, SERIAL, got)
            self.host.cpu_gu_row(x, gate, up, 16, TREE, tree_got)
            self.assertEqual(bytes(want), bytes(got))
            self.assertEqual(bits(tree_got), bits([tree(lanes[:16]), tree(lanes[16:])]))
        fault = build(self.folder, 1)  # unfused multiply-adds
        x = (F*2048)(*[rng.uniform(-4, 4) for _ in range(2048)])
        fault.gu_row(x, gate, up, 16, want, lanes)
        fault.cpu_gu_row(x, gate, up, 16, SERIAL, got)
        # Products by -1, 0, 1 and 2 are exact, so these block sums do not
        # depend on fusion. Only the scaling does.
        self.assertEqual(bytes(want), bytes(got))


if __name__ == "__main__":
    unittest.main()
