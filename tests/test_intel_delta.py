"""Compare the SIMD16 recurrence against the original 128-lane GPU source."""
from array import array
import ctypes as ct
from pathlib import Path
from random import Random
import subprocess
import tempfile
import unittest


class Delta16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        path = Path(temp.name)
        source = (root / "ops.cl").read_text().replace("local float s[", "static float s[")
        (path / "ops_host.inc").write_text(source)
        lib = path / "delta.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-fno-strict-aliasing",
                        "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-I", str(path), str(root / "tests/kv_host.c"), "-lm", "-o", str(lib)],
                       check=True, timeout=30)
        cls.row = ct.CDLL(str(lib)).delta_row
        cls.row.argtypes = [ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_void_p]
        cls.row.restype = None

    def test_mixed_snapshots(self):
        rng = Random(165)
        d, groups, heads, batch = 128, 16, 32, 3
        inner = heads*d
        channels = 2*groups*d + inner
        conv = 8
        beta = conv + batch*channels
        bias = beta + batch*heads*2
        rate = bias + heads
        memory = rate + heads
        output = memory + 4*inner*d
        # Cover the first and last head, and the point where K/Q repeat.
        rows = [128*h + (127 if h%2 else 0) for h in range(heads)]
        for fused in (False, True):
            stride = heads * (2 if fused else 1)
            alpha = beta + heads * (1 if fused else batch)
            p = (ct.c_uint32*32)(conv, beta, alpha, stride, bias, rate, memory, output,
                                  d, groups, heads, batch)
            a = array("f", [-91.0])*(output + batch*inner + 8)
            a[rate:memory] = array("f", (rng.uniform(-1, 0) for _ in range(heads)))
            a[bias:rate] = array("f", (rng.uniform(-2, 2) for _ in range(heads)))
            for row in rows:
                start = memory + row*d
                a[start:start+d] = array("f", (rng.uniform(-2, 2) for _ in range(d)))
            b = a[:]
            fixed = a[:]
            previous = 0
            for committed in (1, 1, 1, 3, 2):
                # New inputs replace the rejected suffix. Leave old states in
                # the other slots so consuming one is visible in the result.
                a[conv:bias] = b[conv:bias] = fixed[conv:bias] = array(
                    "f", (rng.uniform(-0.5, 0.5) for _ in range(bias-conv)))
                a[1] = b[1] = fixed[1] = previous
                for row in rows:
                    self.row(0, row, a.buffer_info()[0], p)
                    self.row(1, row, b.buffer_info()[0], p)
                    self.row(2, row, fixed.buffer_info()[0], p)
                with self.subTest(fused=fused, previous=previous):
                    self.assertTrue(a.tobytes() == b.tobytes(), "Divergent state, output or guard")
                    self.assertTrue(a.tobytes() == fixed.tobytes(), "Fixed B3 state, output or guard mismatch")
                    self.assertNotEqual(b[output + (batch-1)*inner + rows[-1]], -91.0)
                previous = (previous + committed) % 4

    def test_four_step_rollback_against_op9_prefix(self):
        rng = Random(164)
        d, groups, heads, batch = 128, 16, 32, 4
        inner, channels = heads*d, (2*groups+heads)*d
        conv = 8
        beta = conv + batch*channels
        bias = beta + 2*batch*heads
        rate = bias + heads
        memory = rate + heads
        output = memory + 4*inner*d
        rows = (0, groups*d-1, groups*d, inner-1)

        def inputs():
            return array("f", (rng.uniform(-0.5, 0.5) for _ in range(bias-conv)))

        def run(optimized, arena, params):
            for row in rows:
                self.row(optimized, row, arena.buffer_info()[0], params)

        for stride in (32, 64):
            alpha = beta + (heads if stride == 64 else batch*heads)
            p = (ct.c_uint32*32)(conv, beta, alpha, stride, bias, rate, memory, output,
                                  d, groups, heads, batch)
            initial = array("f", [-91.0])*(output + batch*inner + 8)
            initial[rate:memory] = array("f", (rng.uniform(-1, 0) for _ in range(heads)))
            initial[bias:rate] = array("f", (rng.uniform(-2, 2) for _ in range(heads)))
            for slot in range(4):
                for row in rows:
                    start = memory + (slot*inner + row)*d
                    initial[start:start+d] = array("f", (rng.uniform(-2, 2) for _ in range(d)))
            for previous in range(4):
                initial[1] = previous
                initial[conv:bias] = inputs()
                full = initial[:]
                run(1, full, p)
                for row in rows:
                    start = memory + (previous*inner + row)*d
                    self.assertNotEqual(full[start:start+d], initial[start:start+d])
                    self.assertNotEqual(full[output + 3*inner + row], -91.0)
                for committed in range(1, 5):
                    with self.subTest(stride=stride, previous=previous, committed=committed):
                        # op9 writes only the accepted prefix. The optimized
                        # path retains its rejected snapshots until the next
                        # four-step block overwrites all four ring slots.
                        expected = initial[:]
                        prefix = type(p).from_buffer_copy(p)
                        prefix[11] = committed
                        run(0, expected, prefix)
                        if committed == 4:
                            self.assertTrue(expected.tobytes() == full.tobytes(), "B4 mismatch")
                        actual = full[:]
                        expected[1] = actual[1] = (previous + committed) % 4
                        expected[conv:bias] = actual[conv:bias] = inputs()
                        run(0, expected, p)
                        run(1, actual, p)
                        self.assertTrue(expected.tobytes() == actual.tobytes(), "Rollback mismatch")

    def test_fixed_b3_rollback_against_op9_prefix(self):
        rng = Random(166)
        d, groups, heads, batch = 128, 16, 32, 3
        inner, channels = heads*d, (2*groups+heads)*d
        conv = 8
        beta = conv + batch*channels
        bias = beta + 2*batch*heads
        rate = bias + heads
        memory = rate + heads
        output = memory + 4*inner*d
        rows = (0, groups*d-1, groups*d, inner-1)

        def inputs():
            return array("f", (rng.uniform(-0.5, 0.5) for _ in range(bias-conv)))

        def run(mode, arena, params):
            for row in rows:
                self.row(mode, row, arena.buffer_info()[0], params)

        for stride in (32, 64):
            alpha = beta + (heads if stride == 64 else batch*heads)
            p = (ct.c_uint32*32)(conv, beta, alpha, stride, bias, rate, memory, output,
                                  d, groups, heads, batch)
            initial = array("f", [-91.0])*(output + batch*inner + 8)
            initial[rate:memory] = array("f", (rng.uniform(-1, 0) for _ in range(heads)))
            initial[bias:rate] = array("f", (rng.uniform(-2, 2) for _ in range(heads)))
            for slot in range(4):
                for row in rows:
                    start = memory + (slot*inner + row)*d
                    initial[start:start+d] = array("f", (rng.uniform(-2, 2) for _ in range(d)))
            for previous in range(4):
                initial[1] = previous
                initial[conv:bias] = inputs()
                fixed, generic = initial[:], initial[:]
                run(2, fixed, p)
                run(1, generic, p)
                self.assertEqual(fixed.tobytes(), generic.tobytes())
                for committed in range(1, 4):
                    with self.subTest(stride=stride, previous=previous, committed=committed):
                        expected = initial[:]
                        prefix = type(p).from_buffer_copy(p)
                        prefix[11] = committed
                        run(0, expected, prefix)
                        next_slot = (previous + committed) % 4
                        # Only the committed prefix must match before repair.
                        for row in rows:
                            start = memory + (next_slot*inner + row)*d
                            self.assertEqual(expected[start:start+d].tobytes(), fixed[start:start+d].tobytes())
                            for step in range(committed):
                                at = output + step*inner + row
                                self.assertEqual(expected[at:at+1].tobytes(), fixed[at:at+1].tobytes())
                        actual = fixed[:]
                        expected[1] = actual[1] = next_slot
                        expected[conv:bias] = actual[conv:bias] = inputs()
                        # B3 writes the other three slots, so the complete
                        # arena must match again after resuming from the prefix.
                        run(0, expected, p)
                        run(2, actual, p)
                        self.assertTrue(expected.tobytes() == actual.tobytes(), "Fixed B3 rollback mismatch")

    def test_final_pair_after_triple(self):
        # A B3 step beginning at 60, 61 or 62 can leave the cursor at 63
        # with zero, one or two invalid recurrent snapshots. Compare the
        # grouped pair and any serial retry to a clean accepted prefix.
        rng = Random(263)
        d, groups, heads = 128, 16, 32
        inner, channels = heads*d, (2*groups+heads)*d
        conv = 8
        beta = conv + 3*channels
        bias = beta + 6*heads
        rate = bias + heads
        memory = rate + heads
        output = memory + 4*inner*d
        rows = (0, groups*d-1, groups*d, inner-1)

        def run(arena, position, count, offset=0, optimized=False):
            arena[0], arena[1] = position, position%4
            p = (ct.c_uint32*32)(conv+offset*channels, beta+offset*stride,
                                  alpha+offset*stride, stride, bias, rate, memory,
                                  output+offset*inner, d, groups, heads, count)
            for row in rows:
                self.row(optimized, row, arena.buffer_info()[0], p)

        def inputs():
            return array("f", (rng.uniform(-0.5, 0.5) for _ in range(bias-conv)))

        initial = array("f", [-91.0])*(output + 3*inner + 8)
        initial[rate:memory] = array("f", (rng.uniform(-1, 0) for _ in range(heads)))
        initial[bias:rate] = array("f", (rng.uniform(-2, 2) for _ in range(heads)))
        for slot in range(4):
            for row in rows:
                start = memory + (slot*inner + row)*d
                initial[start:start+d] = array("f", (rng.uniform(-2, 2) for _ in range(d)))
        for stride in (32, 64):
            alpha = beta + (heads if stride == 64 else 3*heads)
            for pos in (60, 61, 62):
                initial[conv:bias] = inputs()
                serial, generic, fixed = initial[:], initial[:], initial[:]
                run(serial, pos, 63-pos)
                run(generic, pos, 3, optimized=1)
                run(fixed, pos, 3, optimized=2)
                with self.subTest(stride=stride, cursor=pos, phase="triple"):
                    self.assertEqual(generic.tobytes(), fixed.tobytes())
                # Each graph has its own output scratch. Keep only persistent
                # ring slots from the preceding triple for this comparison.
                serial[output:] = generic[output:] = fixed[output:] = initial[output:]
                serial[conv:bias] = generic[conv:bias] = fixed[conv:bias] = inputs()
                run(generic, 63, 2)
                run(fixed, 63, 2)
                run(serial, 63, 1)
                prefix = serial[:]
                run(serial, 64, 1, 1)
                with self.subTest(stride=stride, cursor=pos, accepted=True):
                    # The host cursor fields differ between one launch and two.
                    self.assertEqual(generic.tobytes()[8:], serial.tobytes()[8:])
                    self.assertEqual(fixed.tobytes()[8:], serial.tobytes()[8:])
                # Replace the rejected prediction at position 64. The correct
                # state must be read from ring slot 0, never rejected slot 1.
                generic[conv:bias] = fixed[conv:bias] = prefix[conv:bias] = inputs()
                run(generic, 64, 1, 1)
                run(fixed, 64, 1, 1)
                run(prefix, 64, 1, 1)
                with self.subTest(stride=stride, cursor=pos, accepted=False):
                    self.assertEqual(generic.tobytes(), prefix.tobytes())
                    self.assertEqual(fixed.tobytes(), prefix.tobytes())

    def test_wrong_shape_is_inactive(self):
        for steps in (3, 4):
            p = (ct.c_uint32*32)()
            p[3] = 32
            p[8:12] = [128, 16, 32, steps]
            for index, value in ((3, 0), (3, 31), (3, 33), (3, 65), (8, 64), (9, 8),
                                 (10, 16), (11, 0), (11, 1), (11, 2), (11, 5), (11, 0xffffffff)):
                bad = type(p).from_buffer_copy(p)
                bad[index] = value
                self.row(1, 0, None, bad)
                self.row(2, 0, None, bad)
            self.row(1, 4096, None, p)
            self.row(2, 4096, None, p)
        # A valid four-position descriptor is still invalid for the fixed B3 entry.
        self.row(2, 0, None, p)
