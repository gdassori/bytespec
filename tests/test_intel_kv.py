"""Execute the actual Intel attention math on 128 cooperative CPU lanes."""
from array import array
import ctypes as ct
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def encode(values, compact):
    return struct.pack(f"<{len(values)}" + ("e" if compact else "f"), *values)


def rotated(values, gains, pos):
    inv = 1 / math.sqrt(sum(x*x for x in values) / len(values) + 1e-5)
    y = [v*inv*g for v, g in zip(values, gains)]
    for j in range(32):
        angle = pos * 1e6**(-j / 32)
        x0, x1 = y[j], y[j+32]
        c, s = math.cos(angle), math.sin(angle)
        y[j], y[j+32] = x0*c - x1*s, x0*s + x1*c
    return y


class IntelKV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        # OpenCL local arrays are shared by the entire workgroup. The C
        # harness executes one group at a time, so static storage suffices.
        source = (root / "ops.cl").read_text().replace("local float s[", "static float s[")
        (path / "ops_host.inc").write_text(source)
        lib = path / "kv.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-fno-strict-aliasing",
                        "-Wall", "-Wextra", "-Werror", "-Wno-attributes", "-I", str(path),
                        str(root / "tests/kv_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.execute = ct.CDLL(str(lib)).execute
        cls.execute.argtypes = [ct.c_uint32]*3 + [ct.c_void_p]*2
        cls.execute.restype = None
        cls.execute_kv_prime = ct.CDLL(str(lib)).execute_kv_prime
        cls.execute_kv_prime.argtypes = [ct.c_uint32, ct.c_void_p, ct.c_void_p]
        cls.execute_kv_prime.restype = None
        cls.attention65 = ct.CDLL(str(lib)).attention65
        cls.attention65.argtypes = [ct.c_uint32]*2 + [ct.c_void_p]*2
        cls.attention65.restype = None

    def check_attention(self, pos, batch, slots=65):
        rng = random.Random(41 + pos)
        d, heads, kv = 256, 4, 2
        stride = kv*d
        width = heads*d
        arena = array("f", [pos, 0])

        def alloc(n, randomize=True):
            index = len(arena)
            arena.extend((rng.uniform(-1, 1) for _ in range(n)) if randomize else [12345.]*n)
            return index

        q, k, v = alloc(batch*2*width), alloc(batch*stride), alloc(batch*stride)
        qg, kg = alloc(d), alloc(d)
        # Ties, signed zero and a binary16 subnormal at the end of a vector.
        arena[v+d-4:v+d] = array("f", [1+2**-11, 1+3*2**-11, -0., 2**-24])
        rotated_q = alloc(batch*width, False)
        y = alloc(batch*width, False)
        prefix = [array("f", (rng.uniform(-1, 1) for _ in range(pos*stride))) for _ in range(2)]
        cached = []
        # The kernel forms the FP32 angle pos*frequency, so its rounding grows with pos.
        angle = 2e-5 * max(1, pos / 64)
        for compact in (0, 1):
            with self.subTest(compact=compact, pos=pos, batch=batch):
                a = arena[:]
                size = slots*stride*(2 if compact else 4)
                caches = []
                for history in prefix:
                    a.extend([12345.]*9)
                    caches.append(len(a))
                    data = encode(history, compact)
                    a.frombytes(data + b"\xa5"*(size-len(data)))
                a.extend([12345.]*19)
                kc, vc = caches
                before = a.tobytes()
                def run(op, groups, *params):
                    p = (ct.c_uint32 * 32)(*params)
                    self.execute(op, groups, batch, a.buffer_info()[0], p)

                run(11, heads+kv, q, k, v, qg, kg, rotated_q, kc, vc, d, heads, kv, 64,
                    bits(1e6), bits(1e-5), compact)
                for t in range(batch):
                    for h in range(heads):
                        i = q + (t*heads+h)*2*d
                        start = rotated_q + (t*heads+h)*d
                        target = rotated(arena[i:i+d], arena[qg:qg+d], pos+t)
                        self.assertLess(max(abs(x-z) for x, z in zip(a[start:start+d], target)), angle)

                # Compare every cache byte with the independently rounded
                # FP32 path. Check all padding, previous and future slots.
                expected = bytearray(before)
                begin, end = 4*rotated_q, 4*(rotated_q + batch*width)
                expected[begin:end] = a.tobytes()[begin:end]
                if not compact:
                    key = a[kc+pos*stride:kc+(pos+batch)*stride]
                    for i in range(batch*kv):
                        start = k + i*d
                        target = rotated(arena[start:start+d], arena[kg:kg+d], pos+i//kv)
                        self.assertLess(max(abs(x-z) for x, z in zip(key[i*d:(i+1)*d], target)), angle)
                    cached = [key, arena[v:v+batch*stride]]
                histories = []
                for base, new in zip(caches, cached):
                    new_bytes = encode(new, compact)
                    start = 4*base + pos*stride*(2 if compact else 4)
                    expected[start:start+len(new_bytes)] = new_bytes
                    fmt = "e" if compact else "f"
                    histories.append(struct.unpack_from(f"<{(pos+batch)*stride}{fmt}", expected, 4*base))
                self.assertTrue(a.tobytes() == expected, "Unexpected cache bytes or overwritten guard")
                if pos+batch <= 128:
                    # One lane per position: the 65-slot kernel must agree bit for bit.
                    old = a[:]
                    p = (ct.c_uint32 * 32)(rotated_q, q, kc, vc, y, d, heads, kv, compact)
                    self.attention65(heads, batch, old.buffer_info()[0], p)
                run(12, heads, rotated_q, q, kc, vc, y, d, heads, kv, compact)
                if pos+batch <= 128:
                    self.assertTrue(a.tobytes() == old.tobytes(), "Changed 65-slot attention bits")
                expected[4*y:4*(y+batch*width)] = a.tobytes()[4*y:4*(y+batch*width)]
                self.assertTrue(a.tobytes() == expected, "Attention changed data outside its output")
                keys, values = histories
                for t in range(batch):
                    for h in range(heads):
                        start = (t*heads+h)*d
                        query = a[rotated_q+start:rotated_q+start+d]
                        # Only positions through this token are visible.
                        offsets = [i*stride + (h//(heads//kv))*d for i in range(pos+t+1)]
                        scores = [sum(x*z for x,z in zip(query, keys[i:i+d])) / math.sqrt(d)
                                  for i in offsets]
                        peak = max(scores)
                        weights = [math.exp(s-peak) for s in scores]
                        mass = sum(weights)
                        for j in range(d):
                            value = sum(w*values[i+j] for w,i in zip(weights, offsets)) / mass
                            gate = arena[q+2*start+d+j]
                            self.assertAlmostEqual(a[y+start+j], value/(1+math.exp(-gate)), delta=2e-6)

    def test_query_free_draft_prime_preserves_cache_and_only_cache(self):
        # The production draft has 16 query heads, two KV heads and 256
        # channels per head. Check rollback at several visible positions.
        d, heads, kv, slots = 256, 16, 2, 65
        stride = kv*d
        for pos in (0, 1, 31, 63):
            for compact in (0, 1):
                with self.subTest(pos=pos, compact=compact):
                    rng = random.Random(400 + pos)
                    a = array("f", [pos, 0])

                    def alloc(n):
                        start = len(a)
                        a.extend(rng.uniform(-1, 1) for _ in range(n))
                        return start

                    q, k, v = alloc(2*heads*d), alloc(stride), alloc(stride)
                    qg, kg, rot = alloc(d), alloc(d), alloc(heads*d)
                    kc, vc = alloc(slots*stride), alloc(slots*stride)
                    alloc(17)
                    p = (ct.c_uint32 * 32)(q, k, v, qg, kg, rot, kc, vc,
                        d, heads, kv, 64, bits(1e7), bits(1e-6), compact)
                    control = a[:]
                    self.execute(11, heads+kv, 1, control.buffer_info()[0], p)

                    # Omitted query data may be stale or uninitialized after
                    # rollback. The repair must never consume or alter it.
                    for start, n in ((q, 2*heads*d), (qg, d), (rot, heads*d)):
                        a[start:start+n] = array("f", [float("nan")])*n
                    before = a.tobytes()
                    self.execute_kv_prime(kv, a.buffer_info()[0], p)
                    expected = bytearray(before)
                    control_bytes = control.tobytes()
                    row_bytes = stride*(2 if compact else 4)
                    for cache in (kc, vc):
                        start = 4*cache + pos*row_bytes
                        end = start + row_bytes
                        expected[start:end] = control_bytes[start:end]
                        self.assertNotEqual(before[start:end], control_bytes[start:end])
                    self.assertEqual(a.tobytes(), expected,
                                     "KV repair differs or overwrites non-KV data")

    def test_first_position_and_final_pair(self):
        for pos, batch in ((0, 1), (63, 2)):
            self.check_attention(pos, batch)

    def test_triples_match_the_65_slot_kernel(self):
        for pos in (1, 31, 62):
            self.check_attention(pos, 3)

    def test_lane_stripes_beyond_128_positions(self):
        # The last 128-position window, the first striped one and a full
        # 1280-slot context with an uneven final stripe.
        for pos, batch, slots in ((125, 3, 129), (126, 3, 129), (1277, 3, 1280)):
            self.check_attention(pos, batch, slots)

    def test_kernel_and_host_share_the_context_limit(self):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        self.assertTrue("#define BS_CONTEXT 2048\n" in (root / "ops.cl").read_text())
        self.assertTrue("MAX_CONTEXT = 2048," in (root / "target.c").read_text())
