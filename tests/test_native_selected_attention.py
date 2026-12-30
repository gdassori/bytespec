"""Compile the standalone selected-key C++20 scalar attention control."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeSelectedAttentionTests(unittest.TestCase):
    def test_selected_attention(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "selected-attention-test"
            subprocess.run([
                os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall",
                "-Wextra", "-Wpedantic", "-Wconversion", "-Wsign-conversion",
                "-Werror", "-I", str(root / "runtime/include"),
                str(root / "runtime/tests/selected_attention_test.cpp"),
                "-o", str(executable),
            ], check=True, timeout=60)
            subprocess.run([str(executable)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
