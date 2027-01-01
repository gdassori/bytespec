"""Check signed U27 matrix planes without a GPU or a checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import mmap
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest


def fixture(width, rows):
    """Build both layouts independently, including opaque binary16 scale bits."""
    blocks = width // 128
    rng = random.Random(width)
    source, low, high, scales = (bytearray() for _ in range(4))
    period = 47
    for _ in range(period):
        for _ in range(blocks):
            payload = bytearray(80)
            for lane in range(16):
                digits = [rng.randrange(27) for _ in range(8)]
                lo = sum((value & 15) << (4*i) for i, value in enumerate(digits))
                struct.pack_into("<I", payload, 4*lane, lo)
                payload[64+lane] = sum((value >> 4) << i for i, value in enumerate(digits))
                signed = sum(((value-13) & 31) << (5*i) for i, value in enumerate(digits))
                low.extend(struct.pack("<I", signed & 0xffffffff))
                high.append(signed >> 32)
            source.extend(payload)
        scale = rng.randbytes(2*blocks)
        source.extend(scale)
        scales.extend(scale)

    def repeat(data):
        n, tail = divmod(rows, period)
        return data*n + data[:tail*(len(data)//period)]

    return repeat(source), repeat(low) + repeat(high) + repeat(scales)


class SignedPlanesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        lib = Path(folder.name) / "planes.so"
        subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-Wno-unknown-pragmas", "-fno-strict-aliasing", "-shared", "-fPIC",
                        str(root / "mat_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        cls.pack = ct.CDLL(str(lib)).repack_planes
        cls.pack.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint32] + [ct.c_size_t]*3
        cls.pack.restype = ct.c_int

    def test_parallel_ranges_and_odd_tail(self):
        for width, rows in ((256, 8192), (2048, 8195)):
            with self.subTest(width=width):
                data, expected = fixture(width, rows)
                size = rows*(width//128)*82
                self.assertEqual(len(expected), size)
                source = ct.create_string_buffer(bytes(data), size)
                dest = ct.create_string_buffer(b"!"*(size+2), size+2)

                def pack(first):
                    return self.pack(source, ct.byref(dest, 1), width, rows, first, min(64, rows-first))

                # Inspect all three write windows before filling in the rest.
                self.assertEqual(pack(64), 1)
                partial = bytearray(b"!"*size)
                for start, step in ((0, 64), (64, 16), (80, 2)):
                    begin = (rows*start + 64*step)*(width//128)
                    end = begin + 64*step*(width//128)
                    partial[begin:end] = expected[begin:end]
                self.assertTrue(dest[1:-1] == partial)
                starts = [i for i in range(0, rows, 64) if i != 64]
                with ThreadPoolExecutor(max_workers=4) as pool:
                    self.assertEqual(list(pool.map(pack, reversed(starts))), [1]*len(starts))
                self.assertTrue(dest[1:-1] == expected)
                self.assertEqual(dest[0] + dest[-1], b"!!")
                self.assertTrue(bytes(source) == data)

    def test_last_block_maximum_geometry(self):
        width, rows = 2048, 248320
        total = rows*(width//128)
        size = total*82
        # Reserve the maximum shape but fault in only the final row and its planes.
        with mmap.mmap(-1, size) as src, mmap.mmap(-1, size) as dst:
            src[-2:] = b"\x01\xfe"
            a, b = (ct.addressof(ct.c_char.from_buffer(m)) for m in (src, dst))
            self.assertEqual(self.pack(a, b, width, rows, rows-1, 1), 1)
            bits = sum((-13 & 31) << (5*i) for i in range(8))
            self.assertEqual(dst[64*total-4:64*total], bits.to_bytes(5, "little")[:4])
            self.assertEqual(dst[80*total-1], bits >> 32)
            self.assertEqual(dst[-2:], src[-2:])

    def test_invalid_ranges_shapes_and_overlaps(self):
        size = 8192*164
        buf = ct.create_string_buffer(2*size)
        a, b = ct.addressof(buf), ct.addressof(buf)+size
        huge = ct.c_size_t(-1).value
        for src, dst in ((None, b), (a, None), (a, a), (a, b-1), (b-1, a), (huge-1, b), (a, huge-1)):
            self.assertEqual(self.pack(src, dst, 256, 8192, 0, 1), 0)
        for width in (0, 128, 255, 512, 1024, 2049, 8192):
            self.assertEqual(self.pack(a, b, width, 8192, 0, 1), 0)
        for rows in (0, 8191, 248321, huge):
            self.assertEqual(self.pack(a, b, 256, rows, 0, 1), 0)
        for first, count in ((0, 0), (0, 8193), (8192, 1), (8191, 2), (huge, 2), (1, huge)):
            self.assertEqual(self.pack(a, b, 256, 8192, first, count), 0)
        self.assertTrue(bytes(buf) == bytes(2*size))
        self.assertEqual(self.pack(a, b, 256, 8192, 0, 1), 1)

    def test_reject_malformed_last_lane_only_in_requested_range(self):
        rows = 8193
        src, dst = (ct.create_string_buffer(164*rows) for _ in range(2))
        block = 164*(rows-1) + 80
        for j in range(8):
            for code in range(27, 32):
                struct.pack_into("<I", src, block+60, (code & 15) << (4*j))
                src[block+79] = 1 << j
                self.assertEqual(self.pack(src, dst, 256, rows, rows-2, 1), 1)
                self.assertEqual(self.pack(src, dst, 256, rows, rows-1, 1), 0)
