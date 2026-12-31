"""Compile the independent native RMS normalization reference and its controls."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeRmsNormTests(unittest.TestCase):
    def test_native_rms_norm(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "rms-norm-test"
            subprocess.run(
                ["c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                 "-Wconversion", "-Wsign-conversion", "-Werror", "-I", str(root / "runtime/include"),
                 str(root / "runtime/tests/rms_norm_test.cpp"), "-o", str(executable)],
                check=True, timeout=60,
            )
            subprocess.run([str(executable)], check=True, timeout=30)
