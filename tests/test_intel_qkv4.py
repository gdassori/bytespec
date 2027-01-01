"""Run the full-size QKV4 host parity fixture in hosted offline CI."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class Qkv4Tests(unittest.TestCase):
    def test_adjacent_and_striped_match_planar_control(self):
        root = Path(__file__).resolve().parents[1] / "runtime/intel/tests"
        with tempfile.TemporaryDirectory() as folder:
            executable = Path(folder) / "qkv4"
            subprocess.run(
                ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-Wno-attributes", "-Wno-unknown-pragmas", "-fno-strict-aliasing",
                 "-ffp-contract=off", str(root / "qkv4.c"), "-lm", "-o",
                 str(executable)], check=True, timeout=60)
            subprocess.run([str(executable)], check=True, timeout=120)
