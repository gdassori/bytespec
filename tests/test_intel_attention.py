"""Compare the long-context attention kernels with op12, bit for bit."""
from array import array
import ctypes as ct
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile
import unittest

D, HEADS, KV, CONTEXT = 256, 16, 2, 2048
STRIDE = KV*D
SCRATCH = 144*CONTEXT
WINDOW, WIDE_SCRATCH = 16, 768*CONTEXT
GROUP, GROUP_SCRATCH = 128, 6144*CONTEXT
NAN = struct.pack("<f", math.nan)


def halves(rng, n):
    """Random binary16 values with a magnitude from 2**-7 to 2."""
    table = bytes((b & 0x83) | ((8 + ((b >> 2) & 7)) << 2) for b in range(256))
    data = bytearray(rng.randbytes(2*n))
    data[1::2] = data[1::2].translate(table)
    return data


class IntelAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        cls.source = (root / "attention.cl").read_text()
        ops = (root / "ops.cl").read_text()
        (path / "ops_host.inc").write_text(ops.replace("local float s[", "static float s["))
        (path / "attention_host.inc").write_text(cls.source)
        lib = path / "attention.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-fno-strict-aliasing",
                        "-Wall", "-Wextra", "-Werror", "-Wno-attributes", "-Wno-unknown-pragmas",
                        "-I", str(path), str(root / "tests/attention_host.c"), "-lm", "-o", str(lib)],
                       check=True, timeout=60)
        host = ct.CDLL(str(lib))
        cls.execute = host.execute
        cls.execute.argtypes = [ct.c_uint32]*3 + [ct.c_void_p]*2
        cls.execute.restype = None
        cls.long = host.attention_long
        cls.long.argtypes = [ct.c_uint32]*2 + [ct.c_void_p]*3
        cls.long.restype = None
        cls.wide = host.attention_wide
        cls.wide.argtypes = cls.long.argtypes
        cls.wide.restype = None
        cls.group = host.attention_group
        cls.group.argtypes = cls.long.argtypes
        cls.group.restype = None
        cls.guarded = host.guarded
        cls.guarded.argtypes = [ct.c_size_t]
        cls.guarded.restype = ct.c_void_p
        cls.unguard = host.unguard
        cls.unguard.argtypes = [ct.c_void_p, ct.c_size_t]
        cls.unguard.restype = None
        cls.root, cls.ops = root, ops
        rng = random.Random(165)
        # One history for every test. Rows 0 and 1 hold signed zeros, the
        # smallest and the largest subnormal and the largest finite half.
        cls.history = []
        for _ in range(2):
            data = halves(rng, CONTEXT*STRIDE)
            special = struct.pack("<8H", 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x7bff, 0xfbff)
            for at in (0, 2*(D-8), 2*(STRIDE+40), 2*(2*STRIDE-8)):
                data[at:at+16] = special
            cls.history.append(bytes(data))

    def run_pair(self, pos, compact, keys_last=False, spare=0, patch=(), batch=3):
        """Run op12 and the two launches on equal arenas that end at a guard
        page behind the last cache row. Returns both outputs. A batch of 16
        runs the kernels of a wide prompt window on their larger scratch."""
        size = {WINDOW: WIDE_SCRATCH, GROUP: GROUP_SCRATCH}.get(batch, SCRATCH)
        rows = min(pos + batch, CONTEXT) + spare
        rng = random.Random(1000*pos)
        head = array("f", [pos, 0])
        width = batch*HEADS*D
        rotated, q, y = 2, 2 + width, 2 + 3*width
        head.extend(rng.uniform(-1, 1) for _ in range(3*width))
        head.extend([12345.]*width)
        head.extend([-7.]*5)
        caches = []
        for data in self.history:
            data = bytearray(data[:2*rows*STRIDE])
            # Rows that no position may read yet.
            stale = 2*(rows - spare)*STRIDE
            data[stale:] = b"\x00\x7e"*(spare*STRIDE)
            caches.append(data)
        for plane, at, bits in patch:
            caches[plane][2*at:2*at+2] = struct.pack("<H", bits)
        if not compact:
            caches = [struct.pack(f"<{rows*STRIDE}f", *struct.unpack(f"<{rows*STRIDE}e", c)) for c in caches]
        span = len(caches[0]) // 4
        first = len(head)
        offsets = (first + span, first) if keys_last else (first, first + span)
        image = bytearray(head.tobytes())
        for plane in (1, 0) if keys_last else (0, 1):
            image += caches[plane]
        floats = len(image) // 4
        p = (ct.c_uint32 * 32)(rotated, q, offsets[0], offsets[1], y, D, HEADS, KV, compact)
        results = []
        for long in (0, 1):
            arena = self.guarded(floats)
            scratch = self.guarded(size)
            try:
                ct.memmove(arena, bytes(image), len(image))
                ct.memmove(scratch, NAN*size, 4*size)
                if long:
                    {WINDOW: self.wide, GROUP: self.group}.get(batch, self.long)(CONTEXT, batch, arena, p, scratch)
                else:
                    self.execute(12, HEADS, batch, arena, p)
                results.append(ct.string_at(arena, len(image)))
            finally:
                self.unguard(arena, floats)
                self.unguard(scratch, size)
        old, new = results
        self.assertEqual(old[:4*y], bytes(image[:4*y]))
        self.assertEqual(old[4*(y+width):], bytes(image[4*(y+width):]))
        self.assertTrue(new == old, "The long attention differs from op12")
        return array("f", old[4*y:4*(y+width)]), pos

    def check_written(self, out, pos, batch=3):
        """Each position of the block writes its rows, unless it is past the context."""
        for t in range(batch):
            row = out[t*HEADS*D:(t+1)*HEADS*D]
            if pos + t + 1 > CONTEXT:
                self.assertTrue(all(x == 12345. for x in row))
            else:
                self.assertFalse(any(x == 12345. for x in row))

    def test_contexts_and_block_positions_match_op12(self):
        for context in (1, 16, 64, 65, 127, 128, 129, 1000, 1256, 2048):
            for t in range(3):
                pos = context - 1 - t
                if pos < 0:
                    continue
                outputs = []
                for compact in (1, 0):
                    with self.subTest(context=context, position=t, compact=compact):
                        out, _ = self.run_pair(pos, compact, keys_last=(context + t) % 2 == 1)
                        self.check_written(out, pos)
                        self.assertTrue(all(math.isfinite(x) for x in out))
                        outputs.append(out.tobytes())
                # Both caches hold the same numbers.
                self.assertEqual(outputs[0], outputs[1])

    def test_windows_of_sixteen_positions_match_op12(self):
        # The first window, contexts that end inside and at the end of a
        # subgroup or a stripe, the benchmark and the last window.
        for pos in (0, 1, 113, 1240, CONTEXT - WINDOW):
            outputs = []
            for compact in (1, 0):
                with self.subTest(pos=pos, compact=compact):
                    out, _ = self.run_pair(pos, compact, keys_last=pos % 2 == 1, batch=WINDOW)
                    self.check_written(out, pos, WINDOW)
                    self.assertTrue(all(math.isfinite(x) for x in out))
                    outputs.append(out.tobytes())
            self.assertEqual(outputs[0], outputs[1])

    def test_groups_of_128_positions_match_op12(self):
        # A group that starts inside a stripe, and the last one.
        for pos, compact in ((113, 0), (CONTEXT - GROUP, 1)):
            with self.subTest(pos=pos, compact=compact):
                out, _ = self.run_pair(pos, compact, keys_last=pos % 2 == 1, batch=GROUP)
                self.check_written(out, pos, GROUP)
                self.assertTrue(all(math.isfinite(x) for x in out))

    def test_a_wide_window_keeps_the_limits_of_op12(self):
        # Positions past the context write nothing, stale rows behind the
        # window are never read, and infinities pass as in op12.
        out, pos = self.run_pair(CONTEXT - 5, 1, batch=WINDOW)
        self.check_written(out, pos, WINDOW)
        out, _ = self.run_pair(77, 1, spare=3, batch=WINDOW)
        self.assertTrue(all(math.isfinite(x) for x in out))
        row = 140
        patch = ((0, row*STRIDE + 17, 0xfc00), (0, (row+9)*STRIDE + D + 200, 0x7c00),
                 (1, 3*STRIDE + 77, 0x7c00), (1, (row+12)*STRIDE + D + 31, 0xfc00))
        out, _ = self.run_pair(row, 1, patch=patch, batch=WINDOW)
        self.assertTrue(any(math.isnan(x) for x in out))
        self.assertTrue(any(math.isinf(x) for x in out))
        self.assertTrue(any(math.isfinite(x) for x in out))

    def test_the_kernels_for_three_positions_reject_a_wider_block(self):
        # Their scratch holds three positions: a fourth must not be written.
        batch = 4
        width = batch*HEADS*D
        arena = array("f", [20, 0] + [.5]*(3*width) + [12345.]*width)
        y = 2 + 3*width
        cache = halves(random.Random(7), 2*24*STRIDE)
        image = arena.tobytes() + bytes(cache)
        floats = len(image) // 4
        p = (ct.c_uint32 * 32)(2, 2 + width, y + width, y + width + 24*STRIDE//2, y, D, HEADS, KV, 1)
        memory, scratch = self.guarded(floats), self.guarded(SCRATCH)
        try:
            ct.memmove(memory, image, len(image))
            ct.memmove(scratch, NAN*SCRATCH, 4*SCRATCH)
            self.long(CONTEXT, batch, memory, p, scratch)
            out = array("f", ct.string_at(memory, len(image))[4*y:4*(y+width)])
        finally:
            self.unguard(memory, floats)
            self.unguard(scratch, SCRATCH)
        self.assertFalse(any(x == 12345. for x in out[:3*HEADS*D]))
        self.assertTrue(all(x == 12345. for x in out[3*HEADS*D:]))

    def test_rows_of_rejected_positions_are_never_read(self):
        for pos in (0, 13, 126, 1021):
            for compact in (1, 0):
                with self.subTest(pos=pos, compact=compact):
                    out, _ = self.run_pair(pos, compact, spare=3)
                    self.assertTrue(all(math.isfinite(x) for x in out))

    def test_infinities_match_op12(self):
        # A key of -inf removes a position or poisons a head, by the sign
        # of its query. An infinite value passes into one channel.
        for pos in (5, 140, 1253):
            row = pos - 2
            patch = ((0, row*STRIDE + 17, 0xfc00), (0, (row+1)*STRIDE + D + 200, 0x7c00),
                     (1, 3*STRIDE + 77, 0x7c00), (1, row*STRIDE + D + 31, 0xfc00))
            for compact in (1, 0):
                with self.subTest(pos=pos, compact=compact):
                    out, _ = self.run_pair(pos, compact, patch=patch)
                    self.assertTrue(any(math.isnan(x) for x in out))
                    self.assertTrue(any(math.isinf(x) for x in out))
                    self.assertTrue(any(math.isfinite(x) for x in out))

    def test_kernels_and_host_share_the_context_limit_and_the_scratch(self):
        self.assertTrue("#define BS_CONTEXT 2048\n" in self.ops)
        self.assertTrue("#define BS_ATTENTION_CONTEXT 2048u\n" in self.source)
        self.assertTrue("#define BS_ATTENTION_SCRATCH (144u * BS_ATTENTION_CONTEXT)\n" in self.source)
        target = (self.root / "target.c").read_text()
        self.assertTrue("ATTENTION_SCRATCH = 144*MAX_CONTEXT" in target)
        # A wide window keeps 48 rows of scores per position, as three do.
        self.assertTrue("#define BS_ATTENTION_WIDE_SCRATCH (768u * BS_ATTENTION_CONTEXT)\n" in self.source)
        self.assertTrue("WIDE_ATTENTION_SCRATCH = 768*MAX_CONTEXT" in target)
        self.assertEqual(768, 48*WINDOW)
        self.assertTrue("#define BS_ATTENTION_GROUP_SCRATCH (6144u * BS_ATTENTION_CONTEXT)\n" in self.source)
        self.assertTrue("GROUP_ATTENTION_SCRATCH = 6144*MAX_CONTEXT" in target)
        self.assertEqual(6144, 48*GROUP)
        self.assertTrue("MAX_CONTEXT = 2048," in target)

    def test_sums_stay_contracted_as_in_op12(self):
        # Each product feeds its sum in one expression, as in op12, so the
        # compiler contracts both kernels alike. No contraction pragma.
        self.assertFalse("FP_CONTRACT" in self.source)
        self.assertEqual(len(re.findall(r"\+= [^;]*\) \* key\[n\];", self.source)), 1)
        self.assertEqual(len(re.findall(r"sum\[h\]\[[01]\] \+= w \* v[01];", self.source)), 2)
