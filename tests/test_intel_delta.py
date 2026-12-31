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
            previous = 0
            for committed in (1, 1, 1, 3, 2):
                # New inputs replace the rejected suffix. Leave old states in
                # the other slots so consuming one is visible in the result.
                a[conv:bias] = b[conv:bias] = array("f", (rng.uniform(-0.5, 0.5) for _ in range(bias-conv)))
                a[1] = b[1] = previous
                for row in rows:
                    self.row(0, row, a.buffer_info()[0], p)
                    self.row(1, row, b.buffer_info()[0], p)
                with self.subTest(fused=fused, previous=previous):
                    self.assertTrue(a.tobytes() == b.tobytes(), "Divergent state, output or guard")
                    self.assertNotEqual(b[output + (batch-1)*inner + rows[-1]], -91.0)
                previous = (previous + committed) % 4

    def test_wrong_shape_is_inactive(self):
        for index, value in ((8, 64), (9, 8), (10, 16), (11, 4)):
            p = (ct.c_uint32*32)()
            p[8:12] = [128, 16, 32, 3]
            p[index] = value
            self.row(1, 0, None, p)
        p[8:12] = [128, 16, 32, 3]
        self.row(1, 4096, None, p)
