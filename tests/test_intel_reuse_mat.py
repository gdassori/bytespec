"""Compare grouped experts at each batch size with serial projections."""
from contextlib import ExitStack
import ctypes as ct
import math
import mmap
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

U, F = ct.c_uint32, ct.c_float
SENTINEL = 1.e6


def members_for(selection):
    words = (U * 32)()
    for expert in set(selection):
        slots = [i for i, x in enumerate(selection) if x == expert]
        words[slots[0]] = sum((slot+1) << (8*i) for i, slot in enumerate(slots))
    return words


class ReuseMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "reuse.so"
        subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-shared", "-fPIC",
                        str(root / "mat_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.host = ct.CDLL(str(lib))
        ptr = ct.c_void_p
        cls.host.reuse_stride.argtypes, cls.host.reuse_stride.restype = [U]*3, U
        cls.host.simulate_reuse_down2.argtypes, cls.host.simulate_reuse_down2.restype = [ptr]*4, U
        cls.host.simulate_reuse_down4.argtypes, cls.host.simulate_reuse_down4.restype = [ptr]*4, U
        cls.host.simulate_reuse_gu2.argtypes, cls.host.simulate_reuse_gu2.restype = [ptr]*7, U
        cls.host.simulate_reuse_gu2_block.argtypes, cls.host.simulate_reuse_gu2_block.restype = [ptr]*7, U
        cls.host.simulate_reuse_gu2_wg32.argtypes, cls.host.simulate_reuse_gu2_wg32.restype = [ptr]*7, U
        cls.host.simulate_reuse_gu2_signed.argtypes, cls.host.simulate_reuse_gu2_signed.restype = [ptr]*7, U
        cls.host.simulate_reuse_down4_signed.argtypes, cls.host.simulate_reuse_down4_signed.restype = [ptr]*4, U
        cls.host.recode_signed.argtypes, cls.host.recode_signed.restype = [U, U, ct.c_size_t, ptr, ptr], ct.c_int
        cls.host.check_signed_words.argtypes, cls.host.check_signed_words.restype = [ct.c_int], U
        cls.host.probe_signed_grid.argtypes, cls.host.probe_signed_grid.restype = [ptr, ct.c_int, U, U, U], None
        for fn, args in (
                (cls.host.pack, [U, U, U, ptr, ptr]),
                (cls.host.simulate, [ptr, ptr, ptr, U]),
                (cls.host.simulate_gu, [ptr]*6),
                (cls.host.simulate_reuse_down, [ptr]*4),
                (cls.host.probe_down2_grid, [ptr, U, U, U]),
                (cls.host.probe_down4_grid, [ptr, U, U, U]),
                (cls.host.probe_gu2_grid, [ptr, U, U, U]),
                (cls.host.probe_gu2_block_grid, [ptr, U, U, U]),
                (cls.host.probe_gu2_wg32_grid, [ptr, U, U, U]),
                (cls.host.simulate_reuse_gu, [ptr]*7)):
            fn.argtypes, fn.restype = args, None

    def setUp(self):
        self.rng = random.Random(65256)
        # Both tiers contain groups of size 1, 2, 3 and 4. Logical expert
        # 255 occupies the first and last slots, exercising the high byte.
        order = [0, 1, 2, 3, 4, 5, 6, 7, 3, 8, 1, 9, 10, 11, 4, 0,
                 10, 4, 2, 11, 12, 1, 0, 13, 9, 8, 14, 6, 5, 3, 1, 0]
        ids = [(255 + i*47) % 256 for i in range(256)]
        self.selection = [ids[i] for i in order]
        self.members = members_for(self.selection)
        lower = ids[:15:2] + ids[15:199]
        upper = ids[1:15:2] + ids[199:]
        down = ids[:15][::-1] + ids[15:]
        self.gate, self.up, self.out = 26000, 43000, 60000
        self.arena = (F * (self.out + 32*2048 + 17))()
        self.arena[:] = [SENTINEL] * len(self.arena)
        self.arena[:32] = self.selection
        for offset, table in ((32, lower), (288, upper), (544, down)):
            self.arena[offset:offset+256] = [-1]*256
            for i, expert in enumerate(table):
                self.arena[offset+expert] = i
        self.arena[800:800+4*2048] = [self.rng.uniform(-1, 1) for _ in range(4*2048)]
        self.arena[9200:9200+32*512] = [self.rng.uniform(-1, 1) for _ in range(32*512)]
        self.gu = (U*32)(800, self.gate, 2048, 512, 4, 67, 528, 8, 0, 32, 0, 192, 256,
                         288, 800, 64, self.up)
        self.down = (U*32)(9200, self.out, 512, 2048, 4, 64, 200, 8, 0, 544, 1, 256, 256)

    def weights(self, kind, width, planes):
        # Allocate just the mapped prefix of each stack. Preserve full row
        # counts and packed strides, including the final row of each plane.
        rows = (512 if width == 2048 else 2048) * planes
        blocks = rows * width // 128
        if kind == 64:
            raw = bytearray(self.rng.randbytes(blocks*40))
            for i, scale in enumerate((2**-24, 0.15, -0.25, 0.7)):
                lo, hi = struct.pack("<e", scale)
                raw[38+i*40::160] = bytes([lo])*(blocks//4)
                raw[39+i*40::160] = bytes([hi])*(blocks//4)
            raw = bytes(raw)
        else:
            raw = self.rng.randbytes(blocks//4*108)
        packed = ct.create_string_buffer(blocks*(50 if kind == 64 else 33))
        self.host.pack(kind, width, rows, raw, packed)
        return packed

    def test_full_rows_both_tiers_and_down_bitwise(self):
        gate_up = [self.weights(kind, 2048, planes) for kind, planes in ((67, 8), (64, 7))*2]
        down = self.weights(64, 512, 15)
        expected = type(self.arena).from_buffer_copy(self.arena)
        # Build the reference one token at a time. Each prefix must leave
        # the remaining outputs and the gaps between tensors untouched.
        for t in range(4):
            gu = type(self.gu).from_buffer_copy(self.gu)
            down_p = type(self.down).from_buffer_copy(self.down)
            gu[0] += t*2048
            gu[1] += t*8*512
            gu[16] += t*8*512
            down_p[0] += t*8*512
            down_p[1] += t*8*2048
            gu[4] = down_p[4] = 1
            gu[8] = down_p[8] = t*8
            self.host.simulate_gu(expected, gu, *gate_up)
            self.host.simulate(expected, down_p, down, 0)
            for start, rows in ((self.gate, 512), (self.up, 512), (self.out, 2048)):
                values = expected[start+t*8*rows:start+(t+1)*8*rows]
                self.assertTrue(all(math.isfinite(v) and v != SENTINEL for v in values))
            if t == 0:
                continue
            batch = t+1
            with self.subTest(batch=batch):
                result = type(self.arena).from_buffer_copy(self.arena)
                self.gu[4] = self.down[4] = batch
                members = members_for(self.selection[:8*batch])
                self.host.simulate_reuse_gu(result, self.gu, *gate_up, members)
                self.host.simulate_reuse_down(result, self.down, down, members)
                self.assertTrue(bytes(expected) == bytes(result))
                if batch in (3, 4):
                    words = [w for w in members if w]
                    self.assertEqual(len(words), 14 if batch == 3 else 15)
                    compact = (U*(8*batch))(*words)
                    gu_compact = type(self.gu).from_buffer_copy(self.gu)
                    down_compact = type(self.down).from_buffer_copy(self.down)
                    gu_compact[20] = down_compact[20] = 1
                    result = type(self.arena).from_buffer_copy(self.arena)
                    self.host.simulate_reuse_gu(result, gu_compact, *gate_up, compact)
                    self.host.simulate_reuse_down(result, down_compact, down, compact)
                    self.assertTrue(bytes(expected) == bytes(result))

    def test_gu2_matches_serial_for_both_tiers_and_ranks(self):
        # Ranks 0/1 each cover three tokens and ranks 12/13 each cover
        # two. This exercises twenty separate reductions per subgroup.
        experts = list(dict.fromkeys(self.selection))
        order = [*range(8), 0, 1, *range(8, 14), 0, 1, 12, 13, 2, 3, 14, 5]
        ids = [experts[i] for i in order]
        self.arena[:24] = ids
        groups = (U*24)(*(w for w in members_for(ids) if w))
        self.assertEqual(groups[:2], [0x110901, 0x120a02])
        self.assertEqual(groups[12:15], [0x130f, 0x1410, 23])
        weights = [self.weights(kind, 2048, planes) for kind, planes in ((67, 8), (64, 7))*2]
        expected = type(self.arena).from_buffer_copy(self.arena)
        for token in range(3):
            serial = type(self.gu).from_buffer_copy(self.gu)
            serial[0] += token*2048
            serial[1] += token*8*512
            serial[16] += token*8*512
            serial[4] = 1
            serial[8] += token*8
            self.host.simulate_gu(expected, serial, *weights)
        for offset in (self.gate, self.up):
            self.assertTrue(all(math.isfinite(v) and v != SENTINEL
                                for v in expected[offset:offset+24*512]))
        self.gu[4], self.gu[20] = 3, 1
        for simulate in (self.host.simulate_reuse_gu2, self.host.simulate_reuse_gu2_block,
                         self.host.simulate_reuse_gu2_wg32):
            with self.subTest(kernel=simulate.__name__):
                result = type(self.arena).from_buffer_copy(self.arena)
                count = simulate(result, self.gu, *weights, groups)
                self.assertEqual(count, 2*24*512)
                self.assertTrue(bytes(result) == bytes(expected))
        # OpenCL block reads require four-byte alignment, not a 64-byte
        # arena offset. Shift the input by one float and compare again.
        self.gu[0] += 1
        self.arena[801:801+3*2048] = self.arena[800:800+3*2048]
        control = type(self.arena).from_buffer_copy(self.arena)
        candidate = type(self.arena).from_buffer_copy(self.arena)
        self.assertEqual(self.host.simulate_reuse_gu2(control, self.gu, *weights, groups), 2*24*512)
        self.assertEqual(self.host.simulate_reuse_gu2_block(candidate, self.gu, *weights, groups), 2*24*512)
        self.assertTrue(bytes(control) == bytes(candidate))

    def test_gu2_block_final_physical_planes_both_tiers(self):
        # Sparse mappings to the last four planes exercise the full stack
        # address calculation, including the final row of each tier.
        low_ids, high_ids = (0, 1, 2, 3), (255, 254, 253, 252)
        order = [expert for pair in zip(low_ids, high_ids) for expert in pair]
        selection = order * 3
        self.arena[:24] = selection
        for offset, ids, planes in ((32, low_ids, 192), (288, high_ids, 64)):
            self.arena[offset:offset+256] = [-1]*256
            for i, expert in enumerate(ids):
                self.arena[offset+expert] = planes-4+i
        groups = (U*24)(*(w for w in members_for(selection) if w))
        self.assertEqual(sum(bool(w) for w in groups), 8)
        with ExitStack() as stack:
            weights = []
            for kind, planes, stride in ((67, 192, 528), (64, 64, 800))*2:
                tail = self.weights(kind, 2048, 4)
                mapping = stack.enter_context(mmap.mmap(-1, planes*512*stride))
                self.assertEqual(len(tail), 4*512*stride)
                mapping[-len(tail):] = tail.raw
                weights.append(ct.addressof(ct.c_char.from_buffer(mapping)))
            expected = type(self.arena).from_buffer_copy(self.arena)
            for token in range(3):
                serial = type(self.gu).from_buffer_copy(self.gu)
                serial[0] += token*2048
                serial[1] += token*8*512
                serial[16] += token*8*512
                serial[4] = 1
                serial[8] += token*8
                self.host.simulate_gu(expected, serial, *weights)
            self.gu[4], self.gu[20] = 3, 1
            for offset in (self.gate, self.up):
                self.assertTrue(all(math.isfinite(v) and v != SENTINEL
                                    for v in expected[offset:offset+24*512]))
            for simulate in (self.host.simulate_reuse_gu2, self.host.simulate_reuse_gu2_block,
                             self.host.simulate_reuse_gu2_wg32):
                with self.subTest(kernel=simulate.__name__):
                    actual = type(self.arena).from_buffer_copy(self.arena)
                    self.assertEqual(simulate(actual, self.gu, *weights, groups), 2*24*512)
                    self.assertTrue(bytes(actual) == bytes(expected))

    def test_gu2_rejects_invalid_geometry_before_member_reads(self):
        self.gu[4], self.gu[20] = 3, 1
        invalid = [(i, self.gu[i] ^ 1) for i in (2, 3, 4, 5, 6, 7, 10, 11, 12, 14, 15, 20)]
        for field, value in invalid + [(4, 4), (20, 2)]:
            with self.subTest(field=field, value=value):
                bad = type(self.gu).from_buffer_copy(self.gu)
                bad[field] = value
                self.assertEqual(self.host.simulate_reuse_gu2(None, bad, *([None]*5)), 0)
                self.assertEqual(self.host.simulate_reuse_gu2_block(None, bad, *([None]*5)), 0)
                self.assertEqual(self.host.simulate_reuse_gu2_wg32(None, bad, *([None]*5)), 0)
        for lo, hi in ((0, 256), (256, 0)):
            bad = type(self.gu).from_buffer_copy(self.gu)
            bad[11], bad[15] = lo, hi
            self.assertEqual(self.host.simulate_reuse_gu2(None, bad, *([None]*5)), 0)
            self.assertEqual(self.host.simulate_reuse_gu2_block(None, bad, *([None]*5)), 0)
            self.assertEqual(self.host.simulate_reuse_gu2_wg32(None, bad, *([None]*5)), 0)
        for grid in ((255, 1, 12), (257, 1, 12), (256, 2, 12), (256, 1, 11), (256, 1, 13)):
            with self.subTest(grid=grid):
                self.host.probe_gu2_grid(self.gu, *grid)
                self.host.probe_gu2_block_grid(self.gu, *grid)
        for grid in ((127, 1, 12), (129, 1, 12), (128, 2, 12), (128, 1, 11), (128, 1, 13)):
            with self.subTest(wg32_grid=grid):
                self.host.probe_gu2_wg32_grid(self.gu, *grid)

    def test_gu2_rejects_bad_tier_indices_before_weight_reads(self):
        self.gu[4], self.gu[20] = 3, 1
        for slot, offset, limit in ((0, 32, 192), (1, 288, 64)):
            index = offset + self.selection[slot]
            original = self.arena[index]
            for value in (-2, 0.5, limit, math.inf, math.nan):
                with self.subTest(slot=slot, value=value):
                    self.arena[index] = value
                    count = self.host.simulate_reuse_gu2(self.arena, self.gu, *([None]*4), (U*24)(slot+1))
                    self.assertEqual(count, 0)
                    self.assertEqual(self.host.simulate_reuse_gu2_block(
                        self.arena, self.gu, *([None]*4), (U*24)(slot+1)), 0)
                    self.assertEqual(self.host.simulate_reuse_gu2_wg32(
                        self.arena, self.gu, *([None]*4), (U*24)(slot+1)), 0)
            self.arena[index] = original

    def serial_down3(self, weights):
        expected = type(self.arena).from_buffer_copy(self.arena)
        for token in range(3):
            serial = type(self.down).from_buffer_copy(self.down)
            serial[0] += token*8*512
            serial[1] += token*8*2048
            serial[4] = 1
            serial[8] += token*8
            self.host.simulate(expected, serial, weights, 0)
        self.assertTrue(all(math.isfinite(v) and v != SENTINEL
                            for v in expected[self.out:self.out+24*2048]))
        return expected

    def test_down_tiles_match_serial_across_both_ranks(self):
        # Z=0 visits a triple at rank 0 and a pair at rank 12. Singletons
        # use the same random row stack, including the last physical plane.
        experts = list(dict.fromkeys(self.selection))
        order = [*range(8), 0, *range(8, 15), 0, 1, 2, 3, 4, 12, 5, 6]
        ids = [experts[i] for i in order]
        self.arena[:24] = ids
        groups = (U*24)(*(w for w in members_for(ids) if w))
        self.assertEqual((groups[0], groups[12], groups[14]), (0x110901, 0x160e, 16))
        weights = self.weights(64, 512, 15)
        expected = self.serial_down3(weights)
        self.down[4], self.down[20] = 3, 1
        for simulate in (self.host.simulate_reuse_down2, self.host.simulate_reuse_down4):
            with self.subTest(kernel=simulate.__name__):
                result = type(self.arena).from_buffer_copy(self.arena)
                self.assertEqual(simulate(result, self.down, weights, groups), 24*2048)
                self.assertTrue(bytes(result) == bytes(expected))

    def test_down4_independent_scales_and_final_physical_row(self):
        # Exercise every rank, including slot 23 mapped to plane 255. Vary
        # all four scales per row so reusing a neighbor's scale is visible.
        self.arena[:24] = range(232, 256)
        self.arena[544:800] = range(256)
        groups = (U*24)(*range(1, 25))
        scales = (0., -0., 2**-24, -2**-17, 0.15, -0.25, 0.7, -3.5, 65504.)
        weights = self.weights(64, 512, 24)
        for row in range(24*2048):
            struct.pack_into("<4e", weights, row*200+192, *self.rng.sample(scales, 4))
        # Only the final 24 planes need physical backing.
        with mmap.mmap(-1, 256*2048*200) as stack:
            stack[-len(weights):] = weights.raw
            address = ct.addressof(ct.c_char.from_buffer(stack))
            expected = self.serial_down3(address)
            self.down[4], self.down[20] = 3, 1
            count = self.host.simulate_reuse_down4(self.arena, self.down, address, groups)
            self.assertEqual(count, 24*2048)
            self.assertTrue(bytes(self.arena) == bytes(expected))

    def test_down_tiles_reject_invalid_geometry_before_member_reads(self):
        self.down[4], self.down[20] = 3, 1
        invalid = [(i, self.down[i] ^ 1) for i in (2, 3, 4, 5, 6, 7, 10, 11, 12, 20)]
        for x, simulate, probe in ((1024, self.host.simulate_reuse_down2, self.host.probe_down2_grid),
                                   (512, self.host.simulate_reuse_down4, self.host.probe_down4_grid)):
            for field, value in invalid + [(4, 4), (20, 2)]:
                with self.subTest(x=x, field=field, value=value):
                    bad = type(self.down).from_buffer_copy(self.down)
                    bad[field] = value
                    self.assertEqual(simulate(None, bad, None, None), 0)
            for grid in ((x-1, 1, 12), (x+1, 1, 12), (x, 2, 12), (x, 1, 11), (x, 1, 13)):
                with self.subTest(grid=grid):
                    probe(self.down, *grid)

    def test_down_tiles_skip_invalid_routes_before_weight_reads(self):
        self.down[4], self.down[20] = 3, 1
        for i in (0, 544+self.selection[0]):
            before = self.arena[i]
            for value in (-1, 0.5, 256, math.inf, math.nan):
                with self.subTest(offset=i, value=value):
                    self.arena[i] = value
                    self.assertEqual(self.host.simulate_reuse_down2(self.arena, self.down, None, (U*24)(1)), 0)
                    self.assertEqual(self.host.simulate_reuse_down4(self.arena, self.down, None, (U*24)(1)), 0)
            self.arena[i] = before

    def recoded(self, kind, width, packed):
        stride = 200 if width == 512 else 528 if kind == 67 else 800
        out = ct.create_string_buffer(len(packed))
        self.assertEqual(self.host.recode_signed(kind, width, len(packed)//stride, packed, out), 1)
        self.assertNotEqual(out.raw, packed.raw)
        # In-place recoding must produce the same bytes.
        again = ct.create_string_buffer(packed.raw, len(packed))
        self.assertEqual(self.host.recode_signed(kind, width, len(packed)//stride, again, again), 1)
        self.assertTrue(again.raw == out.raw)
        return out

    def test_signed_layout_decodes_every_lane_word(self):
        # 3^8 ternary and 5^8 five-level words are valid. All remaining
        # 16-bit and 24-bit patterns must be rejected before any write.
        self.assertEqual(self.host.check_signed_words(0), 3**8)
        self.assertEqual(self.host.check_signed_words(1), 5**8)

    def test_signed_recode_rejects_bad_arguments_without_writing(self):
        packed = self.weights(67, 2048, 1)
        out = ct.create_string_buffer(b"\xa5"*len(packed), len(packed))
        untouched = out.raw
        view = (ct.c_char*len(packed)).from_buffer(packed)
        for kind, width, rows, src, dst in (
                (66, 2048, 512, packed, out), (67, 2048, 0, packed, out), (67, 1024+128, 512, packed, out),
                (67, 2048, 512, None, out), (67, 2048, 512, packed, None),
                (67, 2048, 511, packed, ct.byref(view, 528))):
            with self.subTest(kind=kind, width=width, rows=rows):
                self.assertEqual(self.host.recode_signed(kind, width, rows, src, dst), 0)
        # A single invalid digit in the final row rejects the whole tensor.
        packed[511*528 + 15*32 + 16 + 15] = b"\xc0"
        self.assertEqual(self.host.recode_signed(67, 2048, 512, packed, out), 0)
        self.assertTrue(out.raw == untouched)

    def test_signed_gu2_matches_control_for_both_tiers_and_ranks(self):
        # Same schedule as the paired control: ranks 0/1 hold three tokens,
        # ranks 12/13 two, and the rest one, over both quantizers.
        experts = list(dict.fromkeys(self.selection))
        order = [*range(8), 0, 1, *range(8, 14), 0, 1, 12, 13, 2, 3, 14, 5]
        ids = [experts[i] for i in order]
        self.arena[:24] = ids
        groups = (U*24)(*(w for w in members_for(ids) if w))
        self.assertEqual(groups[:2], [0x110901, 0x120a02])
        self.assertEqual(groups[12:15], [0x130f, 0x1410, 23])
        kinds = ((67, 8), (64, 7))*2
        weights = [self.weights(kind, 2048, planes) for kind, planes in kinds]
        signed = [self.recoded(kind, 2048, w) for (kind, _), w in zip(kinds, weights)]
        tiers = {self.arena[32+e] != -1 for e in ids}
        self.assertEqual(tiers, {True, False})
        expected = type(self.arena).from_buffer_copy(self.arena)
        for token in range(3):
            serial = type(self.gu).from_buffer_copy(self.gu)
            serial[0] += token*2048
            serial[1] += token*8*512
            serial[16] += token*8*512
            serial[4] = 1
            serial[8] += token*8
            self.host.simulate_gu(expected, serial, *weights)
        self.gu[4], self.gu[20] = 3, 1
        control = type(self.arena).from_buffer_copy(self.arena)
        self.assertEqual(self.host.simulate_reuse_gu2(control, self.gu, *weights, groups), 2*24*512)
        result = type(self.arena).from_buffer_copy(self.arena)
        self.assertEqual(self.host.simulate_reuse_gu2_signed(result, self.gu, *signed, groups), 2*24*512)
        self.assertTrue(bytes(result) == bytes(control))
        self.assertTrue(bytes(result) == bytes(expected))
        # The layouts are not interchangeable: the control must not
        # reproduce the result from recoded rows.
        wrong = type(self.arena).from_buffer_copy(self.arena)
        self.host.simulate_reuse_gu2(wrong, self.gu, *signed, groups)
        self.assertFalse(bytes(wrong) == bytes(expected))

    def test_signed_down4_matches_control_with_independent_scales(self):
        # Triple at rank 0, pair at rank 12, singletons elsewhere. Vary
        # all four scales per row, including zeros and subnormals.
        experts = list(dict.fromkeys(self.selection))
        order = [*range(8), 0, *range(8, 15), 0, 1, 2, 3, 4, 12, 5, 6]
        ids = [experts[i] for i in order]
        self.arena[:24] = ids
        groups = (U*24)(*(w for w in members_for(ids) if w))
        self.assertEqual((groups[0], groups[12], groups[14]), (0x110901, 0x160e, 16))
        scales = (0., -0., 2**-24, -2**-17, 0.15, -0.25, 0.7, -3.5, 65504.)
        weights = self.weights(64, 512, 15)
        for row in range(15*2048):
            struct.pack_into("<4e", weights, row*200+192, *self.rng.sample(scales, 4))
        signed = self.recoded(64, 512, weights)
        expected = self.serial_down3(weights)
        self.down[4], self.down[20] = 3, 1
        control = type(self.arena).from_buffer_copy(self.arena)
        self.assertEqual(self.host.simulate_reuse_down4(control, self.down, weights, groups), 24*2048)
        result = type(self.arena).from_buffer_copy(self.arena)
        self.assertEqual(self.host.simulate_reuse_down4_signed(result, self.down, signed, groups), 24*2048)
        self.assertTrue(bytes(result) == bytes(control))
        self.assertTrue(bytes(result) == bytes(expected))

    def test_signed_kernels_reject_invalid_geometry_before_reads(self):
        self.gu[4] = self.down[4] = 3
        self.gu[20] = self.down[20] = 1
        for field in (2, 3, 4, 5, 6, 7, 10, 11, 12, 14, 15, 20):
            bad = type(self.gu).from_buffer_copy(self.gu)
            bad[field] ^= 1
            self.assertEqual(self.host.simulate_reuse_gu2_signed(None, bad, *([None]*5)), 0)
        for field in (2, 3, 4, 5, 6, 7, 10, 11, 12, 20):
            bad = type(self.down).from_buffer_copy(self.down)
            bad[field] ^= 1
            self.assertEqual(self.host.simulate_reuse_down4_signed(None, bad, None, None), 0)
        for down, params, x in ((0, self.gu, 256), (1, self.down, 512)):
            for grid in ((x-1, 1, 12), (x+1, 1, 12), (x, 2, 12), (x, 1, 11), (x, 1, 13)):
                with self.subTest(down=down, grid=grid):
                    self.host.probe_signed_grid(params, down, *grid)

    def test_compact_geometry(self):
        for batch in (2, 3, 4):
            self.assertEqual(self.host.reuse_stride(batch, 0, batch*8), batch*8)
            for z in range(34):
                stride = 4*batch if batch in (3, 4) and z == 4*batch else 0
                self.assertEqual(self.host.reuse_stride(batch, 1, z), stride)
                self.assertEqual(self.host.reuse_stride(batch, 2, z), 0)

    def test_compact_second_rank_survives_invalid_first(self):
        self.gu[4] = self.down[4] = 3
        # Ranks 6..11 are empty, malformed, invalid ID, invalid low tier,
        # invalid high tier and reversed leader. Ranks 18..23 are valid.
        self.arena[8] = -1
        low, high = self.selection[9], self.selection[3]
        self.arena[10] = high
        self.arena[32+low], self.arena[288+high] = 192, 64
        self.arena[544+low], self.arena[544+high] = 256, -1
        # Pair a three-member and a two-member descriptor in Z=0.
        self.arena[12] = self.arena[16] = self.selection[1]
        self.arena[13] = self.arena[17] = self.selection[0]
        sparse = (U*24)()
        sparse[0] = 1 | (14 << 8) | (18 << 16)
        sparse[12] = 13 | (17 << 8)
        sparse[18:] = range(19, 25)
        compact = (U*24)(*sparse)
        compact[6:12] = [0, 25, 9, 10, 11, 5]
        weights = ct.create_string_buffer(15*2048*200)
        for params, fn, buffers in ((self.gu, self.host.simulate_reuse_gu, [weights]*4),
                                    (self.down, self.host.simulate_reuse_down, [weights])):
            expected = type(self.arena).from_buffer_copy(self.arena)
            result = type(self.arena).from_buffer_copy(self.arena)
            fn(expected, params, *buffers, sparse)
            params[20] = 1
            fn(result, params, *buffers, compact)
            for slot in (0, 12, 13, 16, 17, *range(18, 24)):
                self.assertNotEqual(result[params[1] + slot*params[3]], SENTINEL)
            self.assertTrue(bytes(expected) == bytes(result))
            paired = type(self.arena).from_buffer_copy(self.arena)
            if params is self.gu:
                count = self.host.simulate_reuse_gu2(paired, params, *buffers, compact)
                self.assertEqual(count, 2*11*512)
                block = type(self.arena).from_buffer_copy(self.arena)
                self.assertEqual(self.host.simulate_reuse_gu2_block(
                    block, params, *buffers, compact), 2*11*512)
                self.assertTrue(bytes(expected) == bytes(block))
                wg32 = type(self.arena).from_buffer_copy(self.arena)
                self.assertEqual(self.host.simulate_reuse_gu2_wg32(
                    wg32, params, *buffers, compact), 2*11*512)
                self.assertTrue(bytes(expected) == bytes(wg32))
            else:
                count = self.host.simulate_reuse_down2(paired, params, weights, compact)
                self.assertEqual(count, 11*2048)
                four = type(self.arena).from_buffer_copy(self.arena)
                self.assertEqual(self.host.simulate_reuse_down4(four, params, weights, compact), 11*2048)
                self.assertTrue(bytes(expected) == bytes(four))
            self.assertTrue(bytes(expected) == bytes(paired))

    def test_invalid_compact_leaders_are_rejected_before_any_reads(self):
        self.gu[4] = self.down[4] = 3
        self.gu[20] = self.down[20] = 1
        dummy = ct.create_string_buffer(1)
        for z, word in ((0, 25), (0, 256), (2, 1), (0, 0x1901), (0, 0x1a110901), (12, 1), (23, 23),
                        (0, 0x0201), (0, 0x090001), (0, 0x091101)):
            members = (U*24)()
            members[z] = word
            self.host.simulate_reuse_gu(None, self.gu, None, None, dummy, None, members)
            self.host.simulate_reuse_down(None, self.down, None, members)
            self.assertEqual(self.host.simulate_reuse_down2(None, self.down, None, members), 0)
            self.assertEqual(self.host.simulate_reuse_down4(None, self.down, None, members), 0)
            self.assertEqual(self.host.simulate_reuse_gu2(None, self.gu, *([None]*4), members), 0)
            self.assertEqual(self.host.simulate_reuse_gu2_block(None, self.gu, *([None]*4), members), 0)
            self.assertEqual(self.host.simulate_reuse_gu2_wg32(None, self.gu, *([None]*4), members), 0)

    def test_b4_compact_second_rank_and_four_member_prefix(self):
        # One four-member group and 28 singletons fill all 32 slots,
        # exercising both halves of the compact 16-group launch.
        selection = list(range(32))
        for slot in (8, 16, 24):
            selection[slot] = selection[0]
        sparse = members_for(selection)
        words = [w for w in sparse if w]
        self.assertEqual(len(words), 29)
        self.assertEqual(words[0], 0x19110901)
        self.assertNotEqual(words[16], 0)
        # All selector entries map to an allocated zero-filled row stack.
        self.arena[:32] = selection
        self.arena[32:288] = [0]*256
        self.arena[544:800] = [0]*256
        weights = ct.create_string_buffer(2048*800)
        compact = (U*32)(*words)
        for params, fn, buffers in ((self.gu, self.host.simulate_reuse_gu, [weights]*4),
                                    (self.down, self.host.simulate_reuse_down, [weights])):
            expected = type(self.arena).from_buffer_copy(self.arena)
            result = type(self.arena).from_buffer_copy(self.arena)
            fn(expected, params, *buffers, sparse)
            params[20] = 1
            fn(result, params, *buffers, compact)
            self.assertTrue(bytes(expected) == bytes(result))
            for slot in range(32):
                self.assertNotEqual(result[params[1]+slot*params[3]], SENTINEL)

    def test_stale_member_beyond_short_batch_rejects_whole_group(self):
        before = bytes(self.arena)
        weights = ct.create_string_buffer(15*2048*200)
        for batch in (2, 3):
            self.gu[4] = self.down[4] = batch
            # A formerly valid group of four must not write a partial
            # result. The extra Z group also carries a stale leader.
            slots = 8*batch
            for word in (self.members[0], 1 | ((slots+1) << 8)):
                with self.subTest(batch=batch, word=word):
                    members = (U*32)(word)
                    members[slots] = slots+1
                    self.host.simulate_reuse_gu(self.arena, self.gu, *([weights]*4), members)
                    self.host.simulate_reuse_down(self.arena, self.down, weights, members)
                    self.assertTrue(before == bytes(self.arena))

    def test_nonleaders_and_bad_member_words_do_not_write(self):
        # An all-zero table contains only nonleaders. Reject gaps, repeated
        # tokens, reversed order, wrong leader and out-of-bounds slots too.
        before = bytes(self.arena)
        weights = ct.create_string_buffer(15*2048*200)
        for word in (0, 2, 0x0201, 0x090001, 0x091101, 0x2101):
            members = (U*32)(word)
            self.host.simulate_reuse_gu(self.arena, self.gu, weights, weights, weights, weights, members)
            self.host.simulate_reuse_down(self.arena, self.down, weights, members)
            self.assertTrue(before == bytes(self.arena))

    def test_wrong_projection_shapes_do_not_write(self):
        before = bytes(self.arena)
        buf = ct.create_string_buffer(15*2048*200)
        for params, fn, weights in ((self.gu, self.host.simulate_reuse_gu, [buf]*4),
                                    (self.down, self.host.simulate_reuse_down, [buf])):
            invalid = [(field, params[field] ^ 1) for field in (2, 3, 4, 5, 7, 10, 11, 12)]
            for field, value in invalid + [(4, 0), (4, 1)]:
                with self.subTest(kind=params[5], field=field, value=value):
                    bad = type(params).from_buffer_copy(params)
                    bad[field] = value
                    fn(self.arena, bad, *weights, self.members)
                    self.assertTrue(before == bytes(self.arena))
