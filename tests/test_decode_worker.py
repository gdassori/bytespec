import unittest

from benchmarks.native_runtime.decode_worker import COUNT, SEED, VOCAB, measure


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

    def test_invalid_proposal(self):
        with self.assertRaises(ValueError):
            measure(lambda i: (VOCAB-1, None), Draft(lambda i: True))
