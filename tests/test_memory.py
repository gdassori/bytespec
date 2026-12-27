"""Exercise the real native benchmark through its public CLI."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "run_memory.py"


class MemoryBenchmarkTest(unittest.TestCase):
    def test_matrix_schema_and_accounting(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "samples.jsonl"
            cmd = [sys.executable, str(SCRIPT), "--sizes", "1", "--threads", "1,3",
                   "--repeat", "2", "--warmup", "1", "--output", str(output)]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            data = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(data[0]["type"], "metadata")
            self.assertEqual(data[-1]["type"], "complete")
            samples = [d for d in data if d["type"] == "sample"]
            self.assertEqual(len(samples), 8)
            for sample in samples:
                expected = 1024 ** 2 * (2 if sample["mode"] == "copy" else 1)
                self.assertEqual(sample["logical_bytes"], expected)
                self.assertGreater(sample["seconds"], 0)
                self.assertGreater(sample["logical_gb_s"], 0)
                self.assertTrue(sample["validated"])
                self.assertAlmostEqual(sample["logical_gb_s"],
                                       expected / sample["seconds"] / 1e9)
            original = output.read_bytes()
            repeat = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertEqual(output.read_bytes(), original)

    def test_invalid_args_fail_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "bad.jsonl"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--sizes", "0", "--output", str(output)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
