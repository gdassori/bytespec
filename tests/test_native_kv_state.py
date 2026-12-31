"""Compile and exercise the independent C++20 dense KV state."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DenseKvStateTest(unittest.TestCase):
    def test_native_state(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            self.skipTest("C++ compiler unavailable")
        runtime = Path(__file__).resolve().parents[1] / "runtime"
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "kv_state_test"
            subprocess.run(
                [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra",
                 "-Wpedantic", "-Wconversion", "-Wsign-conversion", "-Werror",
                 "-I", str(runtime / "include"),
                 str(runtime / "tests" / "kv_state_test.cpp"), "-o", str(binary)],
                check=True, timeout=90,
            )
            subprocess.run([str(binary)], check=True, timeout=15)
