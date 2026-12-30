"""Independent encodings and fail-closed checks for the Maple repacker."""
from hashlib import sha256
from pathlib import Path
import random
from struct import pack
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import maple_repack as rp, maple_session as m


def encode(trits, kind):
    if kind == rp.TQ1:
        codes = []
        for start, width, height in ((0, 32, 5), (160, 16, 5), (240, 4, 4)):
            for j in range(width):
                value = sum(trits[start+j+width*k] * (81, 27, 9, 3, 1)[k] for k in range(height))
                codes.append((value * 256 + 242) // 243)
        return bytes(codes)
    return bytes(sum(trits[start+j+32*k] << (2*k) for k in range(4))
                 for start in (0, 128) for j in range(32))


def string(s):
    return pack("<Q", len(s)) + s


def fixture(kind):
    header = pack("<4sIQQ", b"GGUF", 3, 169, 2)
    header += string(b"general.file_type") + pack("<II", 4, 36 if kind == rp.TQ1 else 37)
    header += string(b"vocab") + pack("<IIQ", 9, 8, 2) + string(b"x") + string(b"yz")
    tensors, payload = [], bytearray()
    for i in range(168):
        tensors.append(string(f"w{i}".encode()) + pack("<IQQIQ", 2, 256, 16, kind, len(payload)))
        trits = [(j+i) % 3 for j in range(256)]
        payload.extend((encode(trits, kind) + pack("<H", i)) * 16)
    tensors.append(string(b"output") + pack("<IQIQ", 1, 8, 0, len(payload)))
    header += b"".join(reversed(tensors))
    return header + bytes(-len(header) % 32) + payload + bytes(range(32))


class RepackTest(unittest.TestCase):
    def test_all_codewords_and_scales(self):
        rng = random.Random(218)
        src, dst = bytearray(), bytearray()
        for i in range(243):
            trits = rng.choices(range(3), k=256)
            for digit in range(5):
                trits[digit * 32] = (i // 3**digit) % 3
            scale = pack("<H", 65535-i)
            src.extend(encode(trits, rp.TQ1) + scale)
            dst.extend(encode(trits, rp.TQ2) + scale)
        self.assertEqual(rp.blocks(bytes(src)), dst)
        with self.assertRaises(ValueError):
            rp.blocks(src[:-1])

    def test_header_offsets_payload_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.write_bytes(fixture(rp.TQ1))
            expected = fixture(rp.TQ2)
            rp.repack(a, b, len(expected), lambda: None)
            self.assertEqual(b.read_bytes(), expected)
            with self.assertRaises(ValueError):
                rp.repack(a, b, len(expected)+1, self.fail)
            with self.assertRaises(m.hw.Deferred):
                rp.repack(a, b, len(expected), self.defer)

    @staticmethod
    def defer():
        raise m.hw.Deferred("unplugged")

    def test_paced_preparation_and_guard_boundaries(self):
        cool = dict(ac_online=True, cpu_max_c=60)

        def simulate(samples, work):
            clock = 0
            pauses = []

            def sleep(seconds):
                nonlocal clock
                pauses.append(seconds)
                clock += seconds

            def stream(source, target, size, monitor):
                nonlocal clock
                for dt in work:
                    clock += dt
                    monitor()
                return 32

            with patch.object(m.time, "monotonic", side_effect=lambda: clock), \
                    patch.object(m.time, "sleep", side_effect=sleep), \
                    patch.object(m.hw, "conditions", side_effect=samples), \
                    patch.object(rp, "repack", side_effect=stream):
                header = m.paced_repack({"conditions": [], "phase": "prepare"}, None, None, 1)
                self.assertEqual(header, 32)
            return pauses

        self.assertEqual(simulate([cool, cool], [0.03, 0.02, 0.01]), [0.12])
        for temp in (80, 95, 110, None):
            with self.subTest(temp=temp):
                self.assertEqual(simulate([cool, dict(cool, cpu_max_c=temp), cool], [0.51]), [0.12])
        for unsafe in (dict(cool, ac_online=None), dict(cool, ac_online=False)):
            with self.assertRaises(m.hw.Deferred):
                simulate([cool, unsafe], [0.51])
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            simulate([cool, cool], [599.95])

    def test_only_matching_output_is_linked(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)), \
                patch.object(m.hw, "conditions", return_value=dict(ac_online=True, cpu_max_c=61)), \
                patch.object(m.model_cache.shutil, "disk_usage") as disk, patch("builtins.print"):
            disk.return_value.free = 100 * 1024**3
            src = Path(tmp) / "a"
            src.write_bytes(fixture(rp.TQ1))
            result = fixture(rp.TQ2)
            for mode in ("wrong", "header", "local"):
                report = {"files": {}, "conditions": []}
                dst = Path(tmp) / mode
                expected = result if mode == "local" else result[:35] + b"X" + result[36:]
                pin = sha256(expected).hexdigest() if mode != "wrong" else "a" * 64

                def network(report, command, cwd, timeout):
                    self.assertNotEqual(mode, "local")
                    end = int(command[command.index("--range")+1].split("-")[1])
                    self.assertLess(end, len(expected)-1)
                    Path(command[command.index("-o")+1]).write_bytes(expected[:end+1])
                    return b"206"

                with patch.object(m, "guarded", side_effect=network):
                    def fetch():
                        m.fetch(report, dst, "https://example.invalid", pin, len(expected),
                                model=True, source=src)
                    if mode == "wrong":
                        with self.assertRaisesRegex(ValueError, "SHA-256"):
                            fetch()
                        self.assertFalse(dst.exists())
                    else:
                        fetch()
                        self.assertEqual(dst.read_bytes(), expected)
                        self.assertTrue(report["files"][mode]["repacked"])
                        self.assertFalse(report["files"][mode]["downloaded"])
                        self.assertEqual(report["model_transfers"][mode]["network_header"], mode == "header")
