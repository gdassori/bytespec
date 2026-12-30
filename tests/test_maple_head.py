"""Independent Q4_K fixture and offline validation of the two-position control."""
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import maple_head as head, maple_weights as weights


def header(name=b"output.weight", kind=12, shape=(2048, 151936), offset=32):
    entry = (struct.pack("<Q", len(name)) + name
             + struct.pack("<IQQIQ", 2, *shape, kind, offset))
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + entry
    return data + bytes(-len(data) % 32)


def fixture(seed):
    """Construct a row from logical scale, minimum and nibble values."""
    rng = random.Random(seed)
    row, decoded = bytearray(), []
    for b in range(8):
        scales = [rng.randrange(64) for _ in range(8)]
        mins = [rng.randrange(64) for _ in range(8)]
        qs = [rng.randrange(16) for _ in range(256)]
        # Small binary fractions keep all expected partial sums representable.
        row.extend(struct.pack("<ee", 1 / 16, 1 / 8))
        for values in (scales, mins):
            row.extend(values[j] + 64 * (values[j+4] // 16) for j in range(4))
        row.extend(scales[j] % 16 + 16 * (mins[j] % 16) for j in range(4, 8))
        for i in range(0, 256, 64):
            row.extend(qs[i+j] + 16 * qs[i+j+32] for j in range(32))
        decoded.extend((q * scales[i//32] - 2 * mins[i//32]) / 16 for i, q in enumerate(qs))
    return row, decoded


def activation(seed):
    for _ in range(2048):
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        yield ((seed >> 24) - 128) / 128


class ProjectionTest(unittest.TestCase):
    def test_pinned_extraction_and_rejections(self):
        packed, _ = fixture(101)
        payload = header() + bytes(32) + packed
        with tempfile.TemporaryDirectory() as tmp, patch.object(weights, "HEAD_BYTES", len(packed)):
            target = Path(tmp) / "head"
            for data in (payload[:-1], payload + b"x", payload[:-1] + b"z"):
                with self.assertRaises(ValueError):
                    head.extract(io.BytesIO(data), target, len(payload),
                                 hashlib.sha256(payload).hexdigest(), lambda: None)
                self.assertFalse(target.exists())
            meta = head.extract(io.BytesIO(payload), target, len(payload),
                                hashlib.sha256(payload).hexdigest(), lambda: None)
            self.assertEqual(target.read_bytes(), packed)
            self.assertEqual(meta["sha256"], hashlib.sha256(packed).hexdigest())
            self.assertEqual(meta["offset"], len(header()) + 32)

    def test_directory_rejects_wrong_layout(self):
        for raw in (header(kind=35), header(shape=(151936, 2048)), header(name=b"other"),
                    header(offset=4), header()[:-1]):
            with self.assertRaises(ValueError):
                head.head_offset(raw, 6_000_000_000)
        with self.assertRaises(ValueError):
            head.head_offset(header(), weights.HEAD_BYTES)

    def test_pair_summary_keeps_outliers(self):
        raw = dict(rows=151936, verified_values_per_path=303872,
                   pairs=[dict(order=order, separate_ns=20, fused_ns=10) for order in head.ORDERS])
        raw["pairs"][-1]["fused_ns"] = 130
        result = head.summarize(raw)
        self.assertEqual((result["wins"], result["median_ratio"], result["total_ratio"]), (7, 2, 0.8))
        for key, value in (("order", "AB"), ("fused_ns", 0), ("separate_ns", True)):
            with self.assertRaises(ValueError):
                head.summarize(dict(raw, pairs=raw["pairs"][:-1] + [dict(raw["pairs"][-1], **{key: value})]))
        for updates in (dict(rows=1), dict(verified_values_per_path=1), dict(pairs=raw["pairs"][:-2])):
            with self.assertRaises(ValueError):
                head.summarize(dict(raw, **updates))

    def test_native_against_independent_python(self):
        if not Path("/proc/cpuinfo").exists() or not shutil.which("cc"):
            self.skipTest("Requires Linux and a C compiler")
        if not {"avx2", "f16c"} <= set(Path("/proc/cpuinfo").read_text().split()):
            self.skipTest("Requires AVX2 and F16C")
        with tempfile.TemporaryDirectory() as tmp:
            binary, data = (Path(tmp) / name for name in ("head", "data"))
            subprocess.run(["cc", *head.FLAGS, head.SOURCE, "-o", binary], check=True, timeout=30)
            for i in range(4):
                packed, decoded = fixture(i)
                data.write_bytes(packed + b"".join(fixture(n)[0] for n in range(4, 20)))
                result = json.loads(subprocess.check_output([binary, data], timeout=10))
                self.assertEqual(result["verified_values_per_path"], 34)
                for seed, value in zip((165, 166), result["fixture_first"], strict=True):
                    expected = sum(w * x for w, x in zip(decoded, activation(seed), strict=True))
                    self.assertAlmostEqual(value, expected, delta=1e-5)
            for bad in (packed[:-1], bytes.fromhex("007e") + packed[2:]):
                data.write_bytes(bad)
                failure = subprocess.run([binary, data], capture_output=True, timeout=10)
                self.assertIn(failure.returncode, (2, 3))
                self.assertFalse(failure.stdout)
