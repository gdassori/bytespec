"""Direct positional reads into caller-owned draft and target input frames."""
from array import array
import ctypes as ct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_native_verify as fixture
from benchmarks.native_runtime import intel_graph
from benchmarks.native_runtime.intel_gather import Gather, MASK64


class DirectGatherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        core, table = (Path(tmp.name) / f"{name}.gguf" for name in ("core", "table"))
        fixture.checkpoint(core, table)
        graph = intel_graph.build(core)
        graph.metadata["qwen4exp.ple.layer_multipliers"] = [MASK64, MASK64-1, MASK64-2]
        self.core = core.open("rb")
        self.addCleanup(self.core.close)
        self.table = table.open("rb")
        self.addCleanup(self.table.close)
        self.gather = Gather(graph, self.core, self.table)

    def test_direct_frames_match_packed_rows_without_seeking(self):
        for history in ([0], [7], [1, 7, 6], [5, 3, 6], [4, 5, 3, 6], [4]*65):
            with self.subTest(history=history):
                token = self.gather.token_row(history[-1])
                frame = self.gather.rows(history)
                self.assertEqual((len(token), len(frame)), (80, 216))
                self.core.seek(17)
                self.table.seek(29)
                for method, arg, expected in ((self.gather.token_row_into, history[-1], token),
                                              (self.gather.rows_into, history, frame)):
                    buf = (ct.c_ubyte * (len(expected)+2))()
                    buf[0], buf[-1] = 31, 32
                    method(arg, memoryview(buf)[1:-1])
                    self.assertEqual(bytes(buf), b"\x1f" + expected + b"\x20")
                    self.assertEqual((self.core.tell(), self.table.tell()), (17, 29))

    def test_invalid_destinations_and_tokens_do_not_read(self):
        with patch("os.preadv") as read:
            for method, arg, n in ((self.gather.rows_into, [0], 216), (self.gather.token_row_into, 0, 80)):
                for buf in (None, bytes(n), bytearray(n-1), bytearray(n+1), array("H", [0])*(n//2),
                            memoryview(bytearray(2*n))[::2], memoryview(bytearray(n)).cast("B", [2, n//2])):
                    with self.assertRaises(ValueError):
                        method(arg, buf)
            for history in ([], [4, 8], [True, 1], [3]*66, [-1]):
                with self.assertRaises(ValueError):
                    self.gather.rows_into(history, bytearray(216))
            for token in (-1, 8, False):
                with self.assertRaises(ValueError):
                    self.gather.token_row_into(token, bytearray(80))
            read.assert_not_called()

    def test_short_reads_fail_on_each_frame_component(self):
        for lengths in ([79], [80, 67], [80, 68, 0]):
            with patch("os.preadv", side_effect=lengths) as read, self.assertRaisesRegex(ValueError, "Truncated"):
                self.gather.rows_into([5, 3, 6], bytearray(216))
            self.assertEqual(read.call_count, len(lengths))
        with patch("os.preadv", return_value=79), self.assertRaisesRegex(ValueError, "Truncated"):
            self.gather.token_row_into(0, bytearray(80))
