"""Independent packed ternary fixtures for the four attention projections."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import maple_tq2 as tq


def directory(layers=24):
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 4 * layers, 0))
    descriptors = []
    offset = 0
    for i in range(layers):
        for field, rows in (("q", 2048), ("k", 512), ("v", 512), ("output", 2048)):
            name = f"blk.{i}.attn_{field}.weight".encode()
            descriptors.append(struct.pack("<Q", len(name)) + name
                               + struct.pack("<IQQIQ", 2, 2048, rows, 35, offset))
            offset += rows * 528
    data.extend(b"".join(reversed(descriptors)))
    return bytes(data) + bytes(-len(data) % 32)


def encode(seed):
    rng = random.Random(seed)
    raw, values = bytearray(), []
    for b in range(8):
        trits = [rng.randint(-1, 1) for _ in range(256)]
        scale = (b + 1) / 32
        for i in range(0, 256, 128):
            for j in range(32):
                raw.append(sum((1 + trits[i+j+32*k]) * 4**k for k in range(4)))
        raw.extend(struct.pack("<e", scale))
        values.extend(t * scale for t in trits)
    return raw, values


def expected(weights, seed):
    total = 0
    for w in weights:
        seed ^= (seed << 13) & 0xffffffff
        seed ^= seed >> 17
        seed ^= (seed << 5) & 0xffffffff
        total += w * ((seed >> 24) - 128) / 128
    return total


class TernaryTests(unittest.TestCase):
    def test_tensor_directory(self):
        header = directory()
        end = len(header) + 64880640
        spans = list(tq.spans(header, end))
        self.assertEqual(len(spans), 96)
        self.assertEqual(sum(n for _, n in spans), 64880640)
        self.assertEqual([n for _, n in spans[:4]], [2048*528, 512*528, 512*528, 2048*528])
        self.assertEqual(sum(spans[-1]), end)
        for bad, size in ((header, end-1), (directory(23), end),
                          (header.replace(b"attn_k", b"attn_v"), end),
                          (header.replace(b"attn_q", b"attn_z"), end),
                          (header.replace(struct.pack("<IQ", 35, 0), struct.pack("<IQ", 34, 0)), end)):
            with self.assertRaises(ValueError):
                list(tq.spans(bad, size))

    def test_checked_extraction(self):
        row, _ = encode(165)
        data = directory(1) + row * 5120
        with tempfile.TemporaryDirectory() as tmp, patch.object(tq.model, "LAYERS", 1), \
                patch.object(tq, "ROWS", 5120):
            target = Path(tmp) / "weights"
            info = tq.extract(BytesIO(data), target, len(data), sha256(data).hexdigest(), lambda: None)
            self.assertEqual(target.read_bytes(), row * 5120)
            self.assertEqual(info["sha256"], sha256(row * 5120).hexdigest())

    def test_balanced_pairwise_metrics(self):
        r = dict(vnni=True, rows=122880, checked_dots=1966080, checked_outputs=245760,
                 rounds=[dict(order=s, ns=[80, 60, 50, 40]) for s in tq.ORDERS])
        for method in "ABCD":
            self.assertEqual(sorted(s.index(method) for s in tq.ORDERS), sorted(list(range(4))*2))
        r["rounds"][0]["ns"][3] = 400
        v = tq.summarize(r)["comparisons"]["avx2_separate_over_vnni_fused"]
        self.assertEqual((v["median_ratio"], v["wins"]), (2, 7))
        self.assertLess(v["total_ratio"], 1)
        for key, value in (("checked_dots", 0), ("vnni", False), ("rounds", r["rounds"][1:])):
            with self.assertRaises(ValueError):
                tq.summarize(dict(r, **{key: value}))
        for bad in ([1, 2, 3], [1, 2, True, 4], [0, 1, 2, 3]):
            copy = deepcopy(r)
            copy["rounds"][1]["ns"] = bad
            with self.assertRaises(ValueError):
                tq.summarize(copy)

    def test_native_ternary(self):
        if not Path("/proc/cpuinfo").exists() or not shutil.which("cc"):
            self.skipTest("Requires Linux and a C compiler")
        flags = set(Path("/proc/cpuinfo").read_text().split())
        if not {"avx2", "f16c"} <= flags:
            self.skipTest("Requires AVX2 and F16C")
        with tempfile.TemporaryDirectory() as tmp:
            binary, data = (Path(tmp) / name for name in ("project", "weights"))
            for command in tq.commands("cc", binary):
                subprocess.run(command, timeout=45, check=True)
            for seed in range(5):
                raw, weights = encode(seed)
                data.write_bytes(raw + b"".join(encode(i)[0] for i in range(8, 18)))
                result = json.loads(subprocess.check_output([binary, data], timeout=10))
                if "avx_vnni" in flags:
                    self.assertTrue(result["vnni"])
                for value, x in zip(result["fixture_first"], (165, 166), strict=True):
                    self.assertAlmostEqual(value, expected(weights, x), delta=1e-6)
                self.assertEqual(result["checked_dots"], 11 * 2 * 8)
            for bad in (b"\\xff" + raw[1:], raw[:-1], raw[:-2] + b"\\x00\\x7c"):
                data.write_bytes(bad)
                self.assertIn(subprocess.run([binary, data], timeout=10).returncode, (2, 3))
