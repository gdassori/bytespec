"""Numerical tests for native MTP ingress and logical-ID selection."""
from array import array
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest

from speculative.qwen4_shared_repack import repack


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def token_row(rng):
    scales = [0., 2**-24, 2**-14, -0.5, *(rng.uniform(0, 0.25) for _ in range(12))]
    return b"".join(struct.pack("<e", scale) + rng.randbytes(78) for scale in scales)


def dequantize(q8):
    return array("f", (scale * x for scale, *codes in struct.iter_unpack("<e32b", q8) for x in codes))


class MtpKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        # The cooperative harness runs one workgroup at a time. Static
        # storage gives all lanes the same OpenCL local array.
        ops = (root / "ops.cl").read_text()
        mat = (root / "mat.cl").read_text()
        half = mat[mat.index("#define BS_MAT_INLINE"):mat.index("// Nearest binary32")]
        io = (root / "io.cl").read_text().split("// Streaming read", 1)[0]
        for name, source in (("ops_host", ops), ("mtp_io_host", half + io)):
            (path / (name + ".inc")).write_text(source.replace("local float s[", "static float s["))
        lib = path / "mtp_io.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-fno-strict-aliasing",
                        "-Wall", "-Wextra", "-Werror", "-Wno-attributes", "-Wno-unknown-pragmas",
                        "-I", str(path), str(root / "tests/mtp_kernel_host.c"), "-lm", "-o", str(lib)],
                       check=True, timeout=30)
        cls.lib = ct.CDLL(str(lib))
        for fn, args in ((cls.lib.ingress, [ct.c_void_p]), (cls.lib.embeddings, [ct.c_char_p, ct.c_uint32]),
                         (cls.lib.select_tokens, [ct.c_uint32])):
            fn.restype = None
            fn.argtypes = [ct.c_void_p]*2 + args

    def test_pair_and_original_embedding(self):
        rng = Random(165)
        rows = [token_row(rng) for _ in range(4)]
        vectors = [dequantize(repack(row, 66)) for row in rows]
        ple = [b"".join(struct.pack("<e", 0.125) + rng.randbytes(32) for _ in range(64)) for _ in rows]
        frames = b"".join(x + y for x, y in zip(rows, ple, strict=True))
        a = array("f", [-13.0]) * (8 + 4*8192 + 4*2048)
        p = (ct.c_uint32 * 32)(8, 8+4*8192, bits(0.5))
        self.lib.embeddings(a.buffer_info()[0], p, frames, 4)
        for t, vector in enumerate(vectors):
            start = p[0]+t*8192
            self.assertEqual(a[start:start+8192], vector * 4)
            start = p[1]+t*2048
            self.assertEqual(a[start:start+2048], array("f", (0.5*x for x in dequantize(ple[t]))))

        # The first lane is zero and the second is epsilon-dominated.
        eps = 1.e-5
        hidden = array("f", (rng.uniform(-scale, scale) for scale in [0., 1e-5, 0.1, 7.] for _ in range(2048)))
        gains = array("f", (rng.uniform(-1., 1.) for _ in range(5 * 2048)))
        header = array("f", [31.] * 7) + hidden + gains
        header[1] = 0.
        out = len(header)
        a = header + array("f", [-13.]) * (4*4096 + 9)
        p = (ct.c_uint32 * 32)(7, out, 7 + 8192, 7 + 8192 + 2048, bits(eps))
        for row, vector in ((rows[0], vectors[0]), (bytes(1280), [0.]*2048)):
            self.lib.ingress(a.buffer_info()[0], p, row)
            self.assertEqual(a[:out], header)
            self.assertEqual(a[out+4*4096:], array("f", [-13.] * 9))
            for hc in range(4):
                for part, x in enumerate((vector, hidden[hc*2048:(hc+1)*2048])):
                    offset = out + 4096*hc + part*2048
                    start = (1+hc)*2048 if part else 0
                    rms = math.sqrt(math.fsum(v*v for v in x) / 2048 + eps)
                    actual = a[offset:offset+2048]
                    self.assertTrue(all(map(math.isfinite, actual)))
                    error = max(abs(v/rms*gains[start+j] - actual[j]) for j, v in enumerate(x))
                    self.assertLess(error, 2e-6)

    def test_global_hidden_rms_preserves_lane_gains_and_embedding(self):
        rng = Random(33778)
        row = token_row(rng)
        width, size, eps = 2048, 8192, 1.e-6
        gains = array("f", (rng.uniform(-1., 1.) for _ in range(size)))
        for scales in ((0., 1.e-5, 0.1, 7.), (0., 0., 0., 0.)):
            hidden = array("f", (rng.uniform(-s, s) for s in scales for _ in range(width)))
            header = array("f", [0., -1.]) + hidden + array("f", [1.]) * width + gains
            out = len(header)
            p = (ct.c_uint32 * 32)(2, out, 2 + size, 2 + size + width, bits(eps))
            guard = array("f", [-13.]) * 9
            a = header + array("f", [math.nan]) * (2 * size) + guard
            control = a[:]
            control[1] = 0.
            self.lib.ingress(control.buffer_info()[0], p, row)
            self.lib.ingress(a.buffer_info()[0], p, row)
            self.assertEqual(a[:out], header)
            self.assertEqual(a[-len(guard):], guard)
            rms = math.sqrt(math.fsum(x*x for x in hidden) / size + eps)
            expected = [x/rms*g for x, g in zip(hidden, gains, strict=True)]
            for hc in range(4):
                start = out + 2*width*hc
                self.assertEqual(a[start:start+width], control[start:start+width])
                actual = a[start+width:start+2*width]
                self.assertTrue(all(map(math.isfinite, actual)))
                self.assertLess(max(abs(x - expected[hc*width+i]) for i, x in enumerate(actual)), 2.e-6)

    def test_corrected_pair_running_mean_and_reset(self):
        rng = Random(271)
        width, size, eps = 2048, 8192, 1.e-5
        row = token_row(rng)
        gains = array("f", (rng.uniform(-1., 1.) for _ in range(width + size)))
        guard = array("f", [-13.]) * 9
        p = (ct.c_uint32 * 32)(7, 7 + size + len(gains), 7 + size, 7 + size + width, bits(eps))

        def vector(scales):
            return array("f", (rng.uniform(-s, s) for s in scales for _ in range(width)))

        def normalize(x):
            magnitude = math.sqrt(math.fsum(v*v for v in x) / width + eps)
            return [v/magnitude for v in x]

        def close(actual, expected):
            self.assertTrue(all(map(math.isfinite, actual)))
            self.assertLess(max(abs(x-y) for x, y in zip(actual, expected, strict=True)), 3.e-6)

        frame = array("f")
        frame.frombytes(row)
        begin = len(frame)
        start = begin + 2*size
        # Poison the previous mean. An update of weight one must initialize
        # the entire buffer without using its previous contents.
        frame.extend(array("f", [math.nan]) * (3*size))
        frame.extend(guard)
        bias = [0.] * size
        for alpha in (1., 0., 0.5, 1./3., 1.):
            current = vector([0., 1.e-5, 7., 0.5])
            verified = vector([0., 0.25, 1.e-6, 4.])
            predicted = vector([0., 2.e-5, 0.75, 9.])
            frame[begin:start] = verified + predicted
            previous = frame.tobytes()
            header = array("f", [15., alpha, 3., 4., 5., 6., 7.]) + current + gains
            a = header + array("f", [math.nan]) * (2*size) + guard
            self.lib.ingress(a.buffer_info()[0], p, frame.buffer_info()[0])
            self.assertEqual(a[:p[1]], header)
            self.assertEqual(a[-len(guard):], guard)
            self.assertEqual(frame[:start].tobytes(), previous[:start*4])
            self.assertEqual(frame[-len(guard):], guard)
            if not alpha:
                self.assertEqual(frame.tobytes(), previous)
            plain = header + array("f", [math.nan]) * (2*size)
            plain[1] = 0.
            self.lib.ingress(plain.buffer_info()[0], p, row)
            for hc in range(4):
                offset = p[1] + 2*width*hc
                self.assertEqual(a[offset:offset+width], plain[offset:offset+width])
                section = slice(hc*width, (hc+1)*width)
                values = normalize(current[section])
                if alpha:
                    truth = normalize(verified[section])
                    draft = normalize(predicted[section])
                    bias[section] = [(1-alpha)*b + alpha*(v-d) for b, v, d in
                                     zip(bias[section], truth, draft, strict=True)]
                    values = normalize([x+b for x, b in zip(values, bias[section], strict=True)])
                gain = gains[width+hc*width:width+(hc+1)*width]
                close(a[offset+width:offset+2*width], [x*g for x, g in zip(values, gain, strict=True)])
            close(frame[start:start+size], bias)

    def test_invalid_correction_never_reads_frame(self):
        for alpha in (-1.01, -0.5, 1.01, math.inf, math.nan):
            a = array("f", [0., alpha])
            self.lib.ingress(a.buffer_info()[0], None, None)

    def test_permuted_shortlist_and_full_vocabulary(self):
        count, hi = 248320, 40960
        lo = count - hi
        # All high-tier IDs are numerically above the shortlist size.
        a = array("f", [0., 0.]) + array("f", reversed(range(count)))
        upper = len(a)
        lower = upper + 4*hi
        dst = lower + 4*lo
        a.extend(array("f", [-3.]) * (4*count + 4*512 + 1))
        # Two tied high scores in different tiles, with descending logical IDs.
        a[upper+7] = a[upper+hi-2] = 4.
        a[lower+lo-1] = 10.
        a[upper+hi+5] = a[lower+lo+8] = 7.
        a[upper+2*hi+1] = 1.
        a[upper+3*hi+2] = math.nan
        p = (ct.c_uint32 * 32)(upper, lower, 2, dst, count, hi)
        self.lib.select_tokens(a.buffer_info()[0], p, 4)
        for t, pair in enumerate(((10., 0), (7., lo-9), (1., count-2))):
            self.assertEqual(tuple(a[dst+512*t:dst+512*t+2]), pair)
        self.assertEqual(a[dst+3*512], math.inf)
        # The low buffer does not exist in the draft. An ignored low
        # score at its nominal address must never invalidate the winner.
        p[1], p[6] = 0, 1
        a[0] = math.nan
        self.lib.select_tokens(a.buffer_info()[0], p, 1)
        self.assertEqual(tuple(a[dst:dst+2]), (4., lo+1))
        a[upper] = math.inf
        self.lib.select_tokens(a.buffer_info()[0], p, 1)
        self.assertEqual(a[dst], math.inf)
        self.assertEqual(a[-1], -3.)
