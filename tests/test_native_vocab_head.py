"""Exercise the split vocabulary head with the actual native quant kernels."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeVocabularyHeadTests(unittest.TestCase):
    def test_packed_projection(self):
        runtime = Path(__file__).resolve().parents[1] / "runtime"
        with tempfile.TemporaryDirectory() as temporary:
            exe = Path(temporary) / "vocab-head-test"
            subprocess.run(
                ["c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                 "-Wconversion", "-Wsign-conversion", "-Werror",
                 "-DBYTESPEC_TEST_REAL_QUANT", "-I", str(runtime / "include"),
                 str(runtime / "src/gguf.cpp"), str(runtime / "src/quant.cpp"),
                 str(runtime / "src/trit_dot_x86_64.S"),
                 str(runtime / "tests/vocab_head_test.cpp"), "-o", str(exe)],
                check=True, timeout=120,
            )
            subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
