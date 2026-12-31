"""Exercise native mapped split-vocabulary binding on small GGUF fixtures."""
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


def string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def fixture(*, architecture="qwen4exp", changes=None, missing=None, extra=False,
            rotation=None, inverse=False):
    specs = {
        "token_embd.weight": (8, (128, 3), bytes(408)),
        "output_hi.weight": (68, (128, 1), bytes([11]) * 108),
        "output_lo.weight": (66, (128, 2), bytes([22]) * 160),
        "output_inv_perm": (26, (3,), struct.pack("<3i", 2, 0, 1)),
    }
    specs.update(changes or {})
    if missing:
        del specs[missing]
    if extra:
        specs["output.weight"] = (8, (128, 3), bytes(408))
    metadata = string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    if rotation is not None:
        key = "prism.hadamard." + ("inverse_weight_names" if inverse else "weight_names")
        metadata += string(key) + struct.pack("<IIQ", 9, 8, 1) + string(rotation)
    directory, data = bytearray(), bytearray()
    for name, (kind, shape, raw) in specs.items():
        directory += string(name) + struct.pack("<I", len(shape))
        directory += struct.pack(f"<{len(shape)}QIQ", *shape, kind, len(data))
        data += raw
        data += bytes(-len(data) % 32)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(specs), 1 + (rotation is not None))
    header += metadata + directory
    return header + bytes(-len(header) % 32) + data


class NativeVocabularyBindingTests(unittest.TestCase):
    def test_mapped_binding(self):
        runtime = Path(__file__).resolve().parents[1] / "runtime"
        with tempfile.TemporaryDirectory() as temporary:
            exe = Path(temporary) / "vocab-binding-test"
            model = Path(temporary) / "fixture.gguf"
            subprocess.run([
                "c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                "-Wconversion", "-Wsign-conversion", "-Werror", "-I", str(runtime / "include"),
                str(runtime / "src/gguf.cpp"), str(runtime / "tests/vocab_binding_test.cpp"),
                "-o", str(exe),
            ], check=True, timeout=120)
            cases = [
                ({}, None),
                ({"rotation": "unrelated.weight"}, None),
                ({"architecture": "other"}, "Invalid split vocabulary configuration"),
                ({"extra": True}, "Ambiguous vocabulary"),
                ({"missing": "output_lo.weight"}, "Unknown tensor"),
                ({"changes": {"token_embd.weight": (8, (128, 4), bytes(544))}}, "geometry"),
                ({"changes": {"output_hi.weight": (66, (128, 1), bytes(80))}}, "geometry"),
                ({"changes": {"output_lo.weight": (66, (256, 2), bytes(320))}}, "geometry"),
                ({"changes": {"output_lo.weight": (66, (128, 1), bytes(80))}}, "geometry"),
                ({"changes": {"output_hi.weight": (68, (128, 1, 1), bytes(108))}}, "geometry"),
                ({"changes": {"output_inv_perm": (0, (3,), bytes(12))}}, "geometry"),
                ({"changes": {"output_inv_perm": (26, (3, 1), bytes(12))}}, "geometry"),
                ({"rotation": "output_hi.weight"}, "Unsupported rotated weight"),
                ({"rotation": "output_lo.weight", "inverse": True}, "Unsupported rotated weight"),
                ({"rotation": "output_inv_perm"}, "Unsupported rotated weight"),
            ]
            for options, error in cases:
                with self.subTest(options=list(options), error=error):
                    model.write_bytes(fixture(**options))
                    result = subprocess.run([str(exe), str(model)], capture_output=True,
                                            text=True, timeout=10)
                    self.assertEqual(result.returncode, 1 if error else 0, result.stderr)
                    if error:
                        self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main()
