import io
import struct
import unittest
from unittest.mock import patch
from importlib.util import find_spec

from benchmarks.native_runtime.decode_worker import COUNT, SEED, VOCAB, measure, native


class Draft:
    def __init__(self, mode):
        self.mode = mode
        self.calls = []

    def step(self, token, hidden, position):
        self.calls.append((token, hidden, position))
        return token + int(self.mode(position)), None


class DecodeTests(unittest.TestCase):
    def test_depth_one(self):
        def target(i):
            return i + 1, i * 3

        control, none = measure(target)
        self.assertEqual(none, [])
        for mode, count in ((lambda i: True, 64), (lambda i: False, 0), (lambda i: i%2, 32)):
            draft = Draft(mode)
            result, proposals = measure(target, draft)
            self.assertEqual(draft.calls, [(SEED+i+1, 3*(SEED+i), i) for i in range(COUNT)])
            self.assertEqual(result["tokens"], control["tokens"])
            self.assertEqual(result["tokens"], list(range(SEED+2, SEED+66)))
            self.assertEqual(count, sum(a == b for a, b in zip(result["tokens"], proposals)))
            self.assertLessEqual(sum(result["step_ns"]), result["elapsed_ns"])
            self.assertEqual(result["tok_s"], COUNT * 1e9/result["elapsed_ns"])

    @unittest.skipUnless(find_spec("numpy"), "Framing requires NumPy")
    def test_native_framing(self):
        with patch("benchmarks.native_runtime.decode_worker.subprocess.Popen") as launch:
            proc = launch.return_value.__enter__.return_value
            proc.stdin = io.BytesIO()
            proc.stdout = io.BytesIO(struct.pack("<I", 111) + struct.pack("<f", 0.75)*8192)
            proc.wait.return_value = 0
            with native("binary", "core", "table") as step:
                token, hidden = step(248044)
                self.assertEqual(proc.stdin.getvalue(), struct.pack("<I", 248044))
                self.assertEqual(token, 111)
                self.assertEqual(hidden.shape, (4, 2048))
                self.assertTrue((hidden == 0.75).all())
                with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                    step(111)

    def test_invalid_proposal(self):
        with self.assertRaises(ValueError):
            measure(lambda i: (VOCAB-1, None), Draft(lambda i: True))
