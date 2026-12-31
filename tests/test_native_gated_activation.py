"""Compile independent C++20 scalar gated activation controls."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeGatedActivationTests(unittest.TestCase):
    def test_gated_activation(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "gated-activation-test"
            subprocess.run([
                os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall",
                "-Wextra", "-Wpedantic", "-Wconversion", "-Wsign-conversion",
                "-Werror", "-I", str(root / "runtime/include"),
                str(root / "runtime/tests/gated_activation_test.cpp"),
                "-o", str(executable),
            ], check=True, timeout=60)
            subprocess.run([str(executable)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
