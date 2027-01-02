"""One prompt window of 16 positions against the same positions in today's windows.

Every operation that keeps state across positions runs on the CPU in both
schedules: the recurrent history and memory, the attention caches and the
PLE rows. The outputs of each position and the state must be the same bits.
"""
from array import array
import ctypes as ct
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest

U = ct.c_uint32
WINDOW = 16
# Seed and earlier windows, then the 16 positions, then what follows them.
SCHEDULES = (
    ([1], [3, 3, 3, 3, 3, 1], [3]),
    ([1, 1], [3, 3, 3, 3, 3, 1], [1]),
    ([1, 1, 1], [1, 3, 3, 3, 3, 3], [3]),
    ([1, 3], [3, 3, 3, 3, 3, 1] * 2, []),
)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def noise(rng, n, scale=1.0):
    return array("f", (rng.uniform(-scale, scale) for _ in range(n)))


class Layout:
    """Consecutive arena spans. The first two floats are the cursor."""

    def __init__(self):
        self.size = 2

    def take(self, n):
        start = self.size
        self.size += n
        return start


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        source = (root / "ops.cl").read_text().replace("local float s[", "static float s[")
        (path / "ops_host.inc").write_text(source)
        lib = path / "window.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-fno-strict-aliasing",
                        "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-I", str(path), str(root / "tests/kv_host.c"), "-lm", "-o", str(lib)],
                       check=True, timeout=30)
        host = ct.CDLL(str(lib))
        cls.execute = host.execute
        cls.execute.argtypes = [U]*3 + [ct.c_void_p]*2
        cls.execute.restype = None
        cls.row = host.delta_row
        cls.row.argtypes = [U, U, ct.c_void_p, ct.c_void_p]
        cls.row.restype = None

    def compare(self, initial, states, run, fault=None):
        """Run every schedule in today's windows and with windows of 16.

        `run(arena, start, n, wide)` consumes `n` positions and returns the
        outputs of each. `states` are the spans that outlive a window.
        """
        for before, today, after in SCHEDULES:
            wide = [WINDOW] * (sum(today) // WINDOW)
            arenas, outputs = [], []
            for windows in (before + today + after, before + wide + after):
                arena, start, out = initial[:], 0, []
                for n in windows:
                    arena[0], arena[1] = start, start % 4
                    out += run(arena, start, n, n == WINDOW)
                    start += n
                    if fault and n == WINDOW:
                        fault(arena, start)
                arenas.append(arena)
                outputs.append(out)
            with self.subTest(before=before, today=today):
                self.assertEqual(len(outputs[0]), sum(before + today + after))
                equal = all(a.tobytes() == b.tobytes() for a, b in zip(*outputs))
                for at, n in states:
                    equal &= arenas[0][at:at+n].tobytes() == arenas[1][at:at+n].tobytes()
                    self.assertNotEqual(arenas[1][at:at+n].tobytes(), initial[at:at+n].tobytes())
                if fault:
                    self.assertFalse(equal, "An injected fault went unnoticed")
                else:
                    self.assertTrue(equal, "A window of 16 differs from today's windows")

    def recurrent(self, broken=None):
        rng = Random(2480)
        d, groups, heads, taps = 128, 16, 32, 4
        inner, channels = heads*d, (2*groups + heads)*d
        stride, positions = channels + 40, 40
        a = Layout()
        coeff, ring = a.take(taps*channels), a.take((taps + 2)*channels)
        bias, rate, memory = a.take(heads), a.take(heads), a.take(4*inner*d)
        qkv, beta = a.take(WINDOW*stride), a.take(WINDOW*2*heads)
        conv, raw = a.take(WINDOW*channels), a.take(WINDOW*inner)
        initial = array("f", bytes(4*a.size))
        initial[coeff:ring] = noise(rng, taps*channels, 0.5)
        initial[bias:rate] = noise(rng, heads, 2)
        initial[rate:memory] = array("f", (rng.uniform(-1, 0) for _ in range(heads)))
        # The first and last channel, and those where the K/Q groups repeat.
        rows = (0, groups*d - 1, groups*d, inner - 1)
        for slot in range(4):
            for row in rows:
                start = memory + (slot*inner + row)*d
                initial[start:start+d] = noise(rng, d, 2)
        inputs = [(noise(rng, stride, 0.5), noise(rng, 2*heads, 0.5)) for _ in range(positions)]

        def run(arena, start, n, wide):
            for j in range(n):
                arena[qkv + j*stride:qkv + (j+1)*stride] = inputs[start + j][0]
                arena[beta + j*2*heads:beta + (j+1)*2*heads] = inputs[start + j][1]
            at = arena.buffer_info()[0]
            history = (U*32)(qkv, stride, coeff, ring, conv, d, groups, heads, taps, n, bits(1e-5))
            self.execute(8, 2*groups + heads, 1, at, history)
            delta = (U*32)(conv, beta, beta + heads, 2*heads, bias, rate, memory, raw, d, groups, heads, n)
            # The one-position list runs op9, a B3 list its fixed kernel.
            mode = 3 if wide else 2 if n == 3 else 0
            for row in rows:
                self.row(mode, row, at, delta)
            return [arena[conv + j*channels:conv + (j+1)*channels] +
                    array("f", (arena[raw + j*inner + row] for row in rows)) for j in range(n)]

        def fault(arena, cursor):
            # One channel of the history, or one float of the state that
            # the next window resumes from, after each window of 16.
            if broken == "history":
                for slot in range(taps + 2):
                    arena[ring + slot*channels + 5] += 1.0
            else:
                arena[memory + (cursor % 4)*inner*d] += 1.0

        self.compare(initial, [(ring, (taps + 2)*channels), (memory, 4*inner*d)], run,
                     fault if broken else None)

    def test_recurrent_history_and_memory(self):
        self.recurrent()

    def test_recurrent_faults_are_caught(self):
        for broken in ("history", "memory"):
            self.recurrent(broken)

    def test_a_group_of_128_positions_matches_eight_windows(self):
        """The layer-major prompt path (GUI-248): the history of 128
        positions in one launch and the memory in eight launches of 16
        steps on consecutive rows, against eight windows of 16."""
        rng = Random(2481)
        d, groups, heads, taps, count = 128, 16, 32, 4, 128
        inner, channels = heads*d, (2*groups + heads)*d
        stride = channels + 40
        a = Layout()
        coeff, ring = a.take(taps*channels), a.take((taps + 2)*channels)
        bias, rate, memory = a.take(heads), a.take(heads), a.take(4*inner*d)
        qkv, beta = a.take(count*stride), a.take(count*2*heads)
        conv, raw = a.take(count*channels), a.take(count*inner)
        initial = array("f", bytes(4*a.size))
        initial[coeff:ring] = noise(rng, taps*channels, 0.5)
        initial[bias:rate] = noise(rng, heads, 2)
        initial[rate:memory] = array("f", (rng.uniform(-1, 0) for _ in range(heads)))
        rows = (0, groups*d, inner - 1)
        for slot in range(4):
            for row in rows:
                start = memory + (slot*inner + row)*d
                initial[start:start+d] = noise(rng, d, 2)
        inputs = [(noise(rng, stride, 0.5), noise(rng, 2*heads, 0.5)) for _ in range(count)]
        first = 5

        def run(arena, start, n, parts):
            for j in range(n):
                arena[qkv + j*stride:qkv + (j+1)*stride] = inputs[start + j][0]
                arena[beta + j*2*heads:beta + (j+1)*2*heads] = inputs[start + j][1]
            arena[0], arena[1] = first + start, (first + start) % 4
            at = arena.buffer_info()[0]
            self.execute(8, 2*groups + heads, 1, at,
                         (U*32)(qkv, stride, coeff, ring, conv, d, groups, heads, taps, n, bits(1e-5)))
            for part in range(parts):
                k = 16*part
                delta = (U*32)(conv + k*channels, beta + k*2*heads, beta + heads + k*2*heads, 2*heads,
                               bias, rate, memory, raw + k*inner, d, groups, heads, 16)
                for row in rows:
                    self.row(3, row, at, delta)
            return [arena[conv + j*channels:conv + (j+1)*channels] +
                    array("f", (arena[raw + j*inner + row] for row in rows)) for j in range(n)]

        for broken in (False, True):
            group, windows = initial[:], initial[:]
            if broken:
                windows[memory + (first % 4)*inner*d] += 1.0
            outputs = run(group, 0, count, 8), []
            for start in range(0, count, 16):
                outputs[1].extend(run(windows, start, 16, 1))
            equal = all(x.tobytes() == y.tobytes() for x, y in zip(*outputs))
            for at, n in ((ring, (taps + 2)*channels), (memory, 4*inner*d)):
                equal &= group[at:at+n].tobytes() == windows[at:at+n].tobytes()
                self.assertNotEqual(group[at:at+n].tobytes(), initial[at:at+n].tobytes())
            self.assertEqual(equal, not broken)

    def test_wrong_recurrence_shape_is_inactive(self):
        p = (U*32)()
        p[3] = 32
        p[8:12] = [128, 16, 32, WINDOW]
        # A null arena: a rejected launch returns before any load.
        for index, value in ((3, 0), (3, 33), (8, 64), (9, 8), (10, 16), (11, 0), (11, 2), (11, 17)):
            bad = type(p).from_buffer_copy(p)
            bad[index] = value
            self.row(3, 0, None, bad)
        self.row(3, 4096, None, p)
        # The B3 and B4 kernels still refuse a window of 16.
        self.row(1, 0, None, p)
        self.row(2, 0, None, p)

    def test_attention_caches(self):
        rng = Random(2481)
        d, heads, kv, capacity, positions = 256, 16, 2, 40, 40
        a = Layout()
        qn, kn = a.take(d), a.take(d)
        # FP16 keys and values share the span of the FP32 keys.
        keys = a.take(capacity*kv*d)
        values = keys + capacity*kv*d//2
        q, k, v = a.take(WINDOW*heads*2*d), a.take(WINDOW*kv*d), a.take(WINDOW*kv*d)
        rot, result = a.take(WINDOW*heads*d), a.take(WINDOW*heads*d)
        initial = array("f", bytes(4*a.size))
        initial[qn:keys] = noise(rng, 2*d, 2)
        inputs = [(noise(rng, heads*2*d), noise(rng, kv*d), noise(rng, kv*d)) for _ in range(positions)]

        def run(arena, start, n, wide):
            for j in range(n):
                arena[q + j*heads*2*d:q + (j+1)*heads*2*d] = inputs[start + j][0]
                arena[k + j*kv*d:k + (j+1)*kv*d] = inputs[start + j][1]
                arena[v + j*kv*d:v + (j+1)*kv*d] = inputs[start + j][2]
            at = arena.buffer_info()[0]
            append = (U*32)(q, k, v, qn, kn, rot, keys, values, d, heads, kv, 64,
                            bits(1e7), bits(1e-5), 1)
            self.execute(11, heads + kv, n, at, append)
            attend = (U*32)(rot, q, keys, values, result, d, heads, kv, 1)
            self.execute(12, heads, n, at, attend)
            size = heads*d
            return [arena[rot + j*size:rot + (j+1)*size] + arena[result + j*size:result + (j+1)*size]
                    for j in range(n)]

        self.compare(initial, [(keys, capacity*kv*d)], run)

    def test_ple_rows(self):
        rng = Random(2482)
        d, count, taps, order, capacity, positions = 2048, 4, 3, 2, 40, 40
        n = d*count
        a = Layout()
        kn, qn, cn, conv = a.take(n), a.take(n), a.take(n), a.take(n*taps)
        rows = a.take(capacity*n)
        key, hidden, value, gated = a.take(WINDOW*n), a.take(WINDOW*n), a.take(WINDOW*d), a.take(WINDOW*n)
        initial = array("f", bytes(4*a.size))
        initial[kn:rows] = noise(rng, rows - kn, 2)
        inputs = [(noise(rng, n), noise(rng, n), noise(rng, d)) for _ in range(positions)]

        def run(arena, start, m, wide):
            for j in range(m):
                arena[key + j*n:key + (j+1)*n] = inputs[start + j][0]
                arena[hidden + j*n:hidden + (j+1)*n] = inputs[start + j][1]
                arena[value + j*d:value + (j+1)*d] = inputs[start + j][2]
            at = arena.buffer_info()[0]
            gate = (U*32)(key, hidden, value, kn, qn, gated, rows, d, count, bits(1e-5), cn)
            self.execute(13, count, m, at, gate)
            taps_ = (U*32)(hidden, gated, rows, conv, n, taps, order)
            self.execute(14, n//128, m, at, taps_)
            return [arena[hidden + j*n:hidden + (j+1)*n] for j in range(m)]

        self.compare(initial, [(rows, capacity*n)], run)


if __name__ == "__main__":
    unittest.main()
