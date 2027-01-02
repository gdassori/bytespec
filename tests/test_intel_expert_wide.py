"""Bitwise controls for the wide expert kernels expert_items, wide_gu and wide_down."""
import ctypes as ct
import math
from pathlib import Path
from random import Random
import subprocess
import tempfile
import unittest

from test_intel_narrow import inputs

U, F = ct.c_uint32, ct.c_float
# Physical planes that the tests allocate for the low gate/up tier, the
# high tier and the down stack. The maps cover all 256 experts.
LOW, HIGH, DOWN = 24, 16, 40
LOW_DEPTH = 170
MAPS, GATE = 2048, 4096
GU_ROWS, DOWN_ROWS = (0, 1, 255, 510, 511), (0, 1, 1023, 2046, 2047)
# Slots per expert in a window of 1, 3, 8, 16, 24 and 64 positions.
SHARING = {
    1: [1]*8,
    3: [3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    8: [8, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1],
    16: [16, 13, 12, 10, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 3, 3, 2, 2, 1, 1],
    24: [24, 23, 17, 16, 15, 12, 10, 9, 9, 8, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2, 1, 1],
    64: [64, 60, 57, 49, 40, 33, 32, 31, 25, 24, 17, 16, 15, 9, 8, 7, 6, 5, 4, 3, 3, 2, 1, 1],
}


def finite_scales(raw, stride, blocks):
    """Clear the Inf and NaN patterns of the binary16 scales that end each P5 row."""
    table = bytes(b & 0xbf if b & 0x7c == 0x7c else b for b in range(256))
    for row in range(len(raw) // stride):
        high = slice(row*stride + 48*blocks + 1, row*stride + 50*blocks, 2)
        raw[high] = raw[high].translate(table)
    return bytes(raw)


def expected_items(ids, most=8):
    """Independent grouping: runs of up to `most` slots of one expert, at the first of them."""
    words = [0] * (4*len(ids))
    for expert in set(ids):
        slots = [i for i, x in enumerate(ids) if x == expert]
        for first in range(0, len(slots), most):
            for k, slot in enumerate(slots[first:first+most]):
                words[4*slots[first] + k//2] |= (slot+1) << (16*(k % 2))
    return words


class Window:
    """One layer of a window: parameters, a clean arena and the selection."""

    def __init__(self, case, rng, ids, large=False):
        self.ids, self.batch, self.slots = ids, len(ids)//8, len(ids)
        slots, batch = self.slots, self.batch
        self.gate, self.up = GATE, GATE + slots*512
        self.out = self.up + slots*512
        # Outputs first, so that the input vectors end the arena.
        self.x = self.out + slots*2048
        self.act = self.x + batch*2048
        self.gu = (U*32)(self.x, self.gate, 2048, 512, batch, 67, 528, 8, 0, MAPS, 0, LOW_DEPTH, 256,
                         MAPS+256, 800, 256-LOW_DEPTH, self.up)
        self.down = (U*32)(self.act, self.out, 512, 2048, batch, 64, 200, 8, 0, MAPS+512, 1, 256, 256)
        self.gu[20] = self.down[20] = 2
        # NaN patterns wherever a kernel may write.
        arena = (F * (self.act + slots*512))()
        ct.memset(arena, 0xff, ct.sizeof(arena))
        arena[:slots] = ids
        arena[MAPS:MAPS+768] = case.maps
        arena[self.x:] = inputs(rng, batch*2048 + slots*512, large)
        self.clean = arena

    def copy(self):
        return type(self.clean).from_buffer_copy(self.clean)

    def outputs(self, arena, slot, gu_rows=GU_ROWS, down_rows=DOWN_ROWS):
        """The values of one slot in the launched rows."""
        return ([arena[at + slot*512 + row] for at in (self.gate, self.up) for row in gu_rows] +
                [arena[self.out + slot*2048 + row] for row in down_rows])


class WideExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "expert.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-fPIC", "-shared",
                        str(root / "expert_host.c"), "-lm", "-o", str(lib)], check=True, timeout=60)
        cls.host = ct.CDLL(str(lib))
        ptr, size = ct.c_void_p, ct.c_size_t
        for name, args, result in (
                ("group_items", [ptr, ptr, ptr, U], None), ("probe_items", [ptr, U, U, U], None),
                ("run_wide_gu", [ptr]*7 + [ptr, U, U], U), ("run_wide_down", [ptr]*4 + [ptr, U, U], U),
                ("run_serial_gu", [ptr]*6 + [ptr, U], None), ("run_serial_down", [ptr]*3 + [ptr, U], None),
                ("clear_reads", [], None), ("count_reads", [], U),
                ("probe_wide", [ct.c_int, ptr, U, U, U], None),
                ("guarded_wide", [ct.c_int, ptr, size, ptr, ptr, ptr, ptr, size, ptr, U, U, ct.c_int],
                 ct.c_int)):
            fn = getattr(cls.host, name)
            fn.argtypes, fn.restype = args, result
        rng = Random(24800)
        # Experts divisible by three are in the high tier. The first LOW,
        # HIGH and DOWN entries of each order are the planes that exist.
        low = [e for e in range(256) if e % 3]
        high = [e for e in range(256) if e % 3 == 0]
        rng.shuffle(low)
        rng.shuffle(high)
        cls.pool = low[:LOW] + high[:HIGH]
        rest = [e for e in range(256) if e not in cls.pool]
        rng.shuffle(rest)
        down = rng.sample(cls.pool, DOWN) + rest
        cls.maps = [-1.0] * 768
        for offset, order in ((0, low), (256, high), (512, down)):
            for plane, expert in enumerate(order):
                cls.maps[offset + expert] = float(plane)
        cls.first, cls.last = (low[0], high[0], down[0]), (low[LOW-1], high[HIGH-1], down[DOWN-1])
        t3 = [rng.randbytes(LOW*512*528) for _ in range(2)]
        p5 = [finite_scales(bytearray(rng.randbytes(HIGH*512*800)), 800, 16) for _ in range(2)]
        cls.weights = (t3[0], p5[0], t3[1], p5[1])
        cls.down_weights = finite_scales(bytearray(rng.randbytes(DOWN*2048*200)), 200, 4)

    def selection(self, rng, counts, experts=None):
        """Eight distinct experts per position, with the given slots per expert."""
        experts = experts or rng.sample(self.pool, len(counts))
        left = dict(zip(experts, counts))
        ids = []
        for _ in range(sum(counts)//8):
            order = sorted(left, key=lambda e: (-left[e], rng.random()))[:8]
            rng.shuffle(order)
            for expert in order:
                left[expert] -= 1
            ids += order
        self.assertFalse(any(left.values()))
        return [float(e) for e in ids]

    def items(self, window, most=0):
        words = (U * (4*window.slots))()
        p = (U*32)(0, 0, window.slots, most)
        p[20] = 2
        self.host.group_items(window.clean, p, words, window.slots)
        return words

    def rows(self, values):
        return (U*len(values))(*values)

    def wide(self, window, arena, items, layers, gu_rows=GU_ROWS, down_rows=DOWN_ROWS):
        first = self.host.run_wide_gu(arena, window.gu, *self.weights, items,
                                      self.rows(gu_rows), len(gu_rows), layers)
        second = self.host.run_wide_down(arena, window.down, self.down_weights, items,
                                         self.rows(down_rows), len(down_rows), layers)
        return first, second

    def serial(self, window, gu_rows=GU_ROWS, down_rows=DOWN_ROWS):
        """One position at a time with route_gu and mat64, in slot order."""
        arena = window.copy()
        for t in range(window.batch):
            gu = type(window.gu).from_buffer_copy(window.gu)
            down = type(window.down).from_buffer_copy(window.down)
            gu[0] += t*2048
            gu[1] += t*8*512
            gu[16] += t*8*512
            down[0] += t*8*512
            down[1] += t*8*2048
            gu[4] = down[4] = 1
            gu[8] = down[8] = t*8
            self.host.run_serial_gu(arena, gu, *self.weights, self.rows(gu_rows), len(gu_rows))
            self.host.run_serial_down(arena, down, self.down_weights, self.rows(down_rows), len(down_rows))
        return arena

    def test_matches_the_serial_experts_for_every_sharing_count(self):
        rng = Random(24801)
        seen = set()
        for batch, large, strides in ((1, 0, (1, 8)), (3, 0, (24, 5)), (8, 0, (64, 1, 7)), (8, 1, (16,)),
                                      (16, 0, (128, 16, 133)), (16, 1, (32,)), (24, 0, (192, 31)),
                                      (24, 1, (8,)), (64, 0, (512, 64)), (64, 1, (16,))):
            with self.subTest(batch=batch, large=large):
                window = Window(self, rng, self.selection(rng, SHARING[batch]), large)
                items = self.items(window)
                self.assertEqual(list(items), expected_items(window.ids))
                sizes = [sum(1 for k in range(8) if (items[4*s + k//2] >> (16*(k % 2))) & 0xffff)
                         for s in range(window.slots)]
                self.assertEqual(sum(sizes), window.slots)
                seen.update(sizes)
                expected = self.serial(window)
                values = [v for slot in range(window.slots) for v in window.outputs(expected, slot)]
                if large:
                    self.assertFalse(all(map(math.isfinite, values)))
                else:
                    self.assertTrue(all(map(math.isfinite, values)))
                    self.assertGreater(len(set(values)), len(values)*2//3)
                for layers in strides:
                    result = window.copy()
                    # Two sums per slot and gate/up row, one per down row.
                    self.assertEqual(self.wide(window, result, items, layers),
                                     (2*window.slots*len(GU_ROWS), window.slots*len(DOWN_ROWS)))
                    self.assertTrue(bytes(result) == bytes(expected), f"{layers} Z groups")
        # Every item size ran, and so did experts split into several items.
        self.assertEqual(seen, set(range(9)))

    def test_items_of_four_keep_every_bit(self):
        """GUI-248: experts that serve 1 to 16 positions, in items of at most four."""
        rng = Random(24810)
        counts = list(range(16, 0, -1))
        for large, layers in ((0, 136), (0, 32), (1, 16)):
            with self.subTest(large=large, layers=layers):
                window = Window(self, rng, self.selection(rng, counts), large)
                self.assertEqual(window.batch, 17)
                eight, four = self.items(window), self.items(window, 4)
                self.assertEqual(list(eight), expected_items(window.ids))
                self.assertEqual(list(self.items(window, 8)), list(eight))
                self.assertEqual(list(four), expected_items(window.ids, 4))
                sizes = sorted(sum(1 for k in range(8) if (four[4*s + k//2] >> (16*(k % 2))) & 0xffff)
                               for s in range(window.slots) if four[4*s])
                # An expert of n positions has n//4 items of four and the rest in one more.
                self.assertEqual(sizes, sorted([4]*sum(n//4 for n in counts) + [n % 4 for n in counts if n % 4]))
                expected = self.serial(window)
                results = []
                for items in (eight, four):
                    result = window.copy()
                    self.assertEqual(self.wide(window, result, items, layers),
                                     (2*window.slots*len(GU_ROWS), window.slots*len(DOWN_ROWS)))
                    results.append(bytes(result))
                self.assertTrue(results[0] == bytes(expected) and results[1] == bytes(expected))

    def test_all_rows_of_a_window_of_eight(self):
        rng = Random(24802)
        window = Window(self, rng, self.selection(rng, SHARING[8]))
        items = self.items(window)
        gu_rows, down_rows = range(512), range(2048)
        expected = self.serial(window, gu_rows, down_rows)
        result = window.copy()
        self.assertEqual(self.wide(window, result, items, 16, gu_rows, down_rows), (2*64*512, 64*2048))
        self.assertTrue(bytes(result) == bytes(expected))
        # Every output was written and nothing else was.
        self.assertFalse(any(map(math.isnan, result[window.gate:window.x])))
        self.assertTrue(bytes(result)[:4*window.gate] == bytes(window.clean)[:4*window.gate])
        self.assertTrue(bytes(result)[4*window.x:] == bytes(window.clean)[4*window.x:])

    def test_a_changed_position_changes_only_its_own_slots(self):
        rng = Random(24803)
        window = Window(self, rng, self.selection(rng, SHARING[16]))
        items = self.items(window)
        base = window.copy()
        self.wide(window, base, items, 16)
        for position in (0, 7, 15):
            changed = window.copy()
            for i in range(2048):
                changed[window.x + position*2048 + i] = rng.uniform(-4, 4)
            for i in range(8*512):
                changed[window.act + position*8*512 + i] = rng.uniform(-4, 4)
            self.wide(window, changed, items, 16)
            for slot in range(window.slots):
                same = window.outputs(base, slot) == window.outputs(changed, slot)
                self.assertEqual(same, slot//8 != position)

    def test_grouping_kernel(self):
        rng = Random(24804)
        sentinel = 0xffffffff
        for batch in (1, 2, 5, 16, 40, 256):
            # Few experts, so that some serve more than eight or sixteen positions.
            experts = rng.sample(range(256), rng.choice((8, 9, 12, 40)))
            ids = [float(e) for _ in range(batch) for e in rng.sample(experts, 8)]
            # Invalid selections own no item and belong to none.
            for _ in range(batch//4):
                ids[rng.randrange(len(ids))] = rng.choice((-1.0, 256.0, 1.5, math.nan, math.inf, -0.5))
            arena = (F * (3 + len(ids)))(0, 0, 0, *ids)
            p = (U*32)(3, 0, len(ids))
            p[20] = 2
            words = (U * (4*len(ids) + 8))(*[sentinel] * (4*len(ids) + 8))
            # Lanes beyond the last slot store nothing.
            self.host.group_items(arena, p, words, len(ids) + 16)
            valid = [x if x in experts else -1 - i for i, x in enumerate(ids)]
            expected = expected_items(valid)
            for i, x in enumerate(valid):
                if x < 0:
                    expected[4*i:4*i+4] = [0]*4
            self.assertEqual(list(words), expected + [sentinel]*8)
        arena = (F * 24)(*range(24))
        for field, value in ((20, 0), (20, 1), (20, 3), (2, 0), (2, 12), (2, 2056), (2, 4096), (3, 1), (3, 5), (3, 16)):
            p = (U*32)(0, 0, 24)
            p[20] = 2
            p[field] = value
            words = (U*96)(*[sentinel]*96)
            self.host.group_items(arena, p, words, 24)
            self.assertEqual(list(words), [sentinel]*96)
            self.host.probe_items(p, 0, 0, 0)
        p = (U*32)(0, 0, 24)
        p[20] = 2
        for lane, y, z in ((24, 0, 0), (0, 1, 0), (0, 0, 1)):
            self.host.probe_items(p, lane, y, z)

    def test_a_malformed_item_writes_nothing(self):
        rng = Random(24805)
        window = Window(self, rng, self.selection(rng, SHARING[8]))
        good = self.items(window)
        expected = self.serial(window)
        leader = next(s for s in range(window.slots) if good[4*s + 1] >> 16)
        members = [((good[4*leader + k//2] >> (16*(k % 2))) & 0xffff) - 1 for k in range(4)]
        stranger = next(s for s in range(window.slots)
                        if window.ids[s] != window.ids[leader] and s//8 > members[3]//8)
        pair = 8*(members[1]//8)
        # A later slot of the same position, so that only the position rule rejects it.
        twin = pair+7 if members[1] != pair+7 else pair+6
        for name, edit in (
                ("another leader", {0: (members[1]+1) | ((members[1]+1) << 16)}),
                ("no leader", {0: (members[1]+1) << 16}),
                ("out of range", {1: (members[2]+1) | ((window.slots+1) << 16)}),
                ("descending", {1: (members[3]+1) | ((members[2]+1) << 16)}),
                ("two slots of one position", {0: (leader+1) | ((members[1]+1) << 16),
                                               1: (twin+1) | ((members[3]+1) << 16)}),
                ("another expert", {1: (members[2]+1) | ((stranger+1) << 16), 2: 0, 3: 0}),
                ("a member after the end", {1: (members[2]+1), 2: (members[3]+1), 3: 0})):
            with self.subTest(name):
                bad = type(good).from_buffer_copy(good)
                for word, value in edit.items():
                    bad[4*leader + word] = value
                result = window.copy()
                if name == "two slots of one position":
                    # The selection never repeats an expert in a position. If
                    # it did, only the order of the positions rejects the item.
                    result[twin] = window.ids[leader]
                self.wide(window, result, bad, 16)
                for slot in range(window.slots):
                    values = window.outputs(result, slot)
                    if window.ids[slot] == window.ids[leader]:
                        self.assertTrue(all(map(math.isnan, values)))
                    elif window.ids[slot] != window.ids[twin] or name != "two slots of one position":
                        self.assertEqual(values, window.outputs(expected, slot))
        # An invalid expert or an unmapped plane stops only its own item.
        for offset, value in ((leader, -1.0), (leader, 256.0), (leader, 2.5),
                              (MAPS + 512 + int(window.ids[leader]), 256.0)):
            changed = window.copy()
            for slot in range(window.slots) if offset == leader else ():
                if window.ids[slot] == window.ids[leader]:
                    changed[slot] = value
            if offset != leader:
                changed[offset] = value
            self.wide(window, changed, good, 16)
            for slot in range(window.slots):
                mine = window.ids[slot] == window.ids[leader]
                down = window.outputs(changed, slot)[2*len(GU_ROWS):]
                self.assertEqual(all(map(math.isnan, down)), mine)

    def test_wrong_shapes_leave_the_outputs_untouched(self):
        rng = Random(24806)
        window = Window(self, rng, self.selection(rng, SHARING[8]))
        items = self.items(window)
        faults = {0: ((2, 1024), (2, 0), (3, 256), (4, 0), (4, 257), (5, 64), (6, 800), (7, 4),
                      (10, 1), (11, 0), (11, 256), (12, 255), (14, 528), (15, 87), (20, 0),
                      (20, 1), (20, 3)),
                  1: ((2, 2048), (3, 512), (4, 0), (4, 257), (5, 67), (6, 528), (7, 4), (10, 0),
                      (11, 255), (12, 255), (20, 0), (20, 1), (20, 3))}
        for down, base in ((0, window.gu), (1, window.down)):
            rows = DOWN_ROWS if down else GU_ROWS
            wrote = []
            for field, value in faults[down]:
                bad = type(base).from_buffer_copy(base)
                bad[field] = value
                result = window.copy()
                if down:
                    self.host.run_wide_down(result, bad, self.down_weights, items, self.rows(rows), 5, 16)
                else:
                    self.host.run_wide_gu(result, bad, *self.weights, items, self.rows(rows), 5, 16)
                if bytes(result) != bytes(window.clean):
                    wrote.append((field, value))
                # The guard also precedes every load. A miss here would crash.
                self.host.probe_wide(down, bad, 0, 0, 16)
            self.assertEqual(wrote, [])
            # Rows beyond the last one return at once.
            self.host.probe_wide(down, base, 2048 if down else 512, 0, 16)
        # A window of 256 positions is accepted: its slots have no item here.
        wide = type(window.gu).from_buffer_copy(window.gu)
        wide[4] = 256
        empty = (U * (4*2048))()
        result = window.copy()
        self.assertEqual(self.host.run_wide_gu(result, wide, *self.weights, empty, self.rows(GU_ROWS), 5, 64), 0)
        self.assertTrue(bytes(result) == bytes(window.clean))

    def guarded(self, down, window, arena, items, layers, low, short=None):
        buffers = [self.down_weights] if down else list(self.weights)
        sizes = [len(b) for b in buffers]
        arena_bytes, item_bytes = ct.sizeof(arena), ct.sizeof(items)
        if short == "arena":
            arena_bytes -= 4
        elif short == "items":
            item_bytes -= 4
        elif short is not None:
            sizes[short] -= 4
        rows = DOWN_ROWS if down else GU_ROWS
        return self.host.guarded_wide(
            down, arena, arena_bytes, window.down if down else window.gu,
            (ct.c_char_p * len(buffers))(*buffers), (ct.c_size_t * len(sizes))(*sizes),
            items, item_bytes, self.rows(rows), len(rows), layers, low)

    def test_accesses_stay_inside_the_weights_the_items_and_the_arena(self):
        rng = Random(24807)
        # The first and the last plane of each stack, and a last slot that leads an item.
        edge = list(dict.fromkeys(self.first + self.last))
        others = [e for e in self.pool if e not in edge]
        counts = [8, 8, 5, 4, 3, 2] + [1]*34
        experts = edge + rng.sample(others, len(counts) - len(edge))
        while True:
            ids = self.selection(rng, counts, experts)
            if ids.count(ids[-1]) == 1:
                break
        window = Window(self, rng, ids)
        items = self.items(window)
        expected = self.serial(window)
        for low in (0, 1):
            result = window.copy()
            self.assertEqual(self.guarded(0, window, result, items, 16, low), 1)
            self.assertEqual(self.guarded(1, window, result, items, 16, low), 1)
            self.assertTrue(bytes(result) == bytes(expected))
        # Four bytes less must fault, so the pages do guard each end.
        for down, shorts in ((0, (0, 1, 2, 3, "items")), (1, (0, "items", "arena"))):
            for short in shorts:
                self.assertEqual(self.guarded(down, window, window.copy(), items, 16, 0, short), 0,
                                 f"kernel {down}, buffer {short}")

    def test_load_counts(self):
        rng = Random(24808)
        window = Window(self, rng, self.selection(rng, SHARING[16]))
        items = self.items(window)
        low = [self.maps[int(e)] != -1.0 for e in window.ids]
        # Per lane and block: one read of sixteen bytes for each code plane
        # of each matrix, and eight input reads for each member that the
        # code computes: 1, 2, 4 or 8 for an item of that many or fewer.
        gu = down = 0
        for slot in range(window.slots):
            size = sum(1 for k in range(8) if (items[4*slot + k//2] >> (16*(k % 2))) & 0xffff)
            if size:
                width = next(n for n in (1, 2, 4, 8) if n >= size)
                gu += 16 * ((4 if low[slot] else 6) + 8*width)
                down += 4 * (3 + 8*width)
        for layers in (16, 128):
            self.host.clear_reads()
            result = window.copy()
            self.host.run_wide_gu(result, window.gu, *self.weights, items, self.rows(GU_ROWS), 5, layers)
            self.assertEqual(self.host.count_reads(), 16 * 5 * gu)
            self.host.clear_reads()
            self.host.run_wide_down(result, window.down, self.down_weights, items, self.rows(DOWN_ROWS), 5, layers)
            self.assertEqual(self.host.count_reads(), 16 * 5 * down)


if __name__ == "__main__":
    unittest.main()
