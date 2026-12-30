"""Compile and test the independent C++20 runtime in the existing offline CI."""
from io import BytesIO
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from speculative.qwen4_gguf_header import TYPES, read_directory


def text(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def layout_fixture():
    metadata = text("general.architecture") + struct.pack("<I", 8) + text("qwen4exp")
    infos, data = bytearray(), bytearray()
    for kind, (name, block, size) in TYPES.items():
        infos += text("fixture." + name)
        infos += struct.pack("<IQQIQ", 2, block, 2, kind, len(data))
        data += bytes(size*2)
        data += bytes((-len(data)) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(TYPES), 1) + metadata + infos
    return header + bytes((-len(header)) % 32) + data


class NativeRuntimeTests(unittest.TestCase):
    def test_native_build_and_cross_language_layouts(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            build = workspace / "build"
            subprocess.run(["make", "-C", str(root / "runtime"), "-j2",
                            f"BUILD={build}", "test"],
                           check=True, timeout=120)
            executable = build / "bytespec-inspect"
            raw = layout_fixture()
            file = workspace / "model.gguf"
            file.write_bytes(raw)
            reference = read_directory(BytesIO(raw), len(raw))
            result = subprocess.run([str(executable), str(file)], check=True,
                                    capture_output=True, text=True, timeout=10)
            rows = result.stdout.splitlines()
            self.assertEqual(rows[0], "qwen4exp")
            expected = [
                f"{t.name}\t{t.tensor_type.name}\t{t.n_bytes}\t{reference.data_base+t.offset}"
                for t in reference.tensors
            ]
            self.assertEqual(rows[1:], expected)
            file.write_bytes(raw[:-64])
            invalid = subprocess.run([str(executable), str(file)], capture_output=True,
                                     text=True, timeout=10)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(invalid.stdout, "")


if __name__ == "__main__":
    unittest.main()
