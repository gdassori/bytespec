"""Native MTP controller and graph binding tests."""
from copy import deepcopy
import ctypes as ct
import json
import struct
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_intel_lookup
from test_intel_mtp_graph import fixture
from benchmarks.native_runtime import intel_lookup as lookup, intel_mtp_session as session

from benchmarks.native_runtime import intel_mtp as mtp, intel_worker as worker


def host_fixture(graph):
    """Send the Python recording and its exact matrix metadata to the C mock."""
    weights = mtp.matrices(graph)
    indices = {name: index for index, name in enumerate(weights)}
    program = mtp.commands(graph, indices, worker.Command)
    out = sys.stdout.buffer
    out.write(struct.pack("<5I", graph.hidden, graph.winners, len(program),
                          len(graph.programs[1]), len(weights)))
    for tensor in weights.values():
        shape = tensor.shape + (1,) * (3-len(tensor.shape))
        out.write(struct.pack("<4I", tensor.kind, *shape))
    out.write(bytes(program))


class MtpTests(unittest.TestCase):
    def setUp(self):
        self.base = test_intel_lookup.LookupTests()
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        self.target = target = self.base.target
        target.counts.update(dict.fromkeys(mtp.VARIANTS.values(), 1625))
        target.counts.update(dict.fromkeys(mtp.TRIPLES.values(), 1625))
        target.info = [0]*5
        target.gather.token_row = lambda token: struct.pack("<I", token).ljust(1280, b"\0")
        lib = target.lib
        self.recordings = []
        lib.bs_reset = self.reset_target
        lib.bs_create = lambda *_: 123
        lib.bs_destroy = lambda *_: None
        lib.bs_mtp_reset = self.reset
        lib.bs_mtp_step = self.step
        lib.bs_mtp_record = lambda engine, prime, count, cmds: count
        lib.bs_weight = lambda *_: mtp.PACKED_BYTES
        self.reset()
        self.mode = "mixed"

    def reset_target(self, engine, address, length, variant):
        self.recordings.append(variant)
        self.base.reset()

    def reset(self, *args):
        self.kv = []

    def step(self, engine, pos, prime, row, hc, result, output):
        token, = struct.unpack_from("<I", row)
        tag = ct.string_at(ct.addressof(hc), 1)[0]
        true = tag == pos
        self.assertLessEqual(pos, len(self.kv))
        if true:
            self.assertEqual(self.kv[:pos], [(i, self.base.tokens[i]) for i in range(pos)])
            self.assertEqual(token, self.base.tokens[pos])
        else:
            self.assertEqual(tag, 100+pos)
            self.assertEqual(token, self.last)
        self.kv[pos:] = [(tag, token)]
        if prime:
            self.assertTrue(true)
            self.assertIsNone(result)
            self.assertIsNone(output)
        else:
            correct = self.mode == "all" or (self.mode == "mixed" and pos % 5 not in (0, 3))
            self.last = self.base.tokens[pos+1] if correct else 999
            ct.cast(result, ct.POINTER(mtp.U))[0] = self.last
            ct.memset(ct.addressof(output), 101+pos, ct.sizeof(mtp.HC))
        return 1

    def record(self):
        control, report = self.base.record()
        report["lookup4"] = self.base.validate(control, report)
        with patch("benchmarks.native_runtime.intel_mtp_graph.build", return_value=fixture()):
            data = mtp.run(self.target, None, SimpleNamespace(fileno=lambda: 0), worker.Command)
        report["worker_wall_ns"] = perf_counter_ns() - report["worker_start_ns"]
        return data, report

    def validate(self, data, report):
        path = self.base.root / session.FILE
        path.write_text(json.dumps(data))
        return session.validate(self.base.root, report)

    def test_rebuild_and_greedy_parity(self):
        for mode in ("all", "mixed", "none"):
            self.mode = mode
            with self.subTest(mode=mode):
                data, report = self.record()
                result = self.validate(data, report)
                depth = result["depth"]
                self.assertEqual(set(depth["tok_s"]), set(mtp.DEPTH_ARMS))
                self.assertTrue(all(len(rates) == 8 for rates in depth["tok_s"].values()))
                for arm, width in mtp.WIDTHS.items():
                    roll = depth["stats"][arm]
                    self.assertEqual(roll["accepted"]+roll["submissions"], 64)
                    self.assertEqual(roll["proposals"], (width-1)*(roll["submissions"]-roll["serial_steps"]))
                    self.assertEqual(len(depth["times"][arm]), 8)
                    if mode == "all":
                        self.assertEqual(roll["serial_steps"], 64 % width)
                        self.assertEqual(roll[f"committed_1_to_{width}"], [0]*(width-1)+[64//width])
                    if mode == "none":
                        self.assertEqual((roll["accepted"], roll["serial_steps"]), (0, width-1))
                self.assertEqual(depth["stats"]["mtp4"], result["mtp"])
                self.assertEqual(mtp.TRIPLES, {"mtp3": 22, "delta": 24, "wide": 25, "both": 26})
                order = (*mtp.TRIPLE_ORDER, *mtp.TRIPLES)
                self.assertEqual(self.recordings[-len(order):], [mtp.TRIPLES[k] for k in order])
                triple = result["triple"]
                self.assertEqual(triple["speedup_vs_triple"]["mtp3"], 1)
                for arm in mtp.TRIPLES:
                    self.assertEqual(triple["stats"][arm], depth["stats"]["mtp3"])
                    self.assertEqual(len(triple["tok_s"][arm]), 8)
                    self.assertEqual(len(triple["times"][arm]), 8)
                stats = result["mtp"]
                self.assertEqual(stats["accepted"]+stats["submissions"], 64)
                self.assertEqual(len(result["times"]), 4)
                self.assertEqual(set(result["tok_s"]), set(mtp.ARMS))
                self.assertEqual(result["teacher_matches"], {"all": 64, "mixed": 38, "none": 0}[mode])
                if mode == "all":
                    self.assertEqual(stats["committed_1_to_4"], [0, 0, 0, 16])
                if mode == "none":
                    self.assertEqual((stats["submissions"], stats["serial_steps"]), (64, 3))
                self.assertEqual(data["mtp"]["tokens"], self.base.tokens[1:])
                self.assertEqual(self.target.history, [worker.SEED, *self.base.tokens[:-1]])

    def test_reject_forged_timing_results_or_prefix(self):
        data, report = self.record()
        self.validate(data, report)
        first = mtp.ORDER.index("mtp")
        trial = ("trials", first)
        block = trial + ("blocks", 0)
        triple = ("depth", "trials", mtp.DEPTH_ORDER.index("mtp3"))
        pair = ("depth", "replays", "mtp2")
        both = ("triple", "trials", mtp.TRIPLE_ORDER.index("both"))
        delta = ("triple", "replays", "delta")
        for path, value in [
                (both + ("arm",), "wide"), (both + ("queue_ns", 0), 10**12),
                (both + ("blocks", 0, "winners", 2), 111),
                (both + ("blocks", 0, "proposals", 1), 555),
                (delta + ("hidden_sha256",), "c"*64), (delta + ("teacher", 53), 888),
                (("depth", "trials", 0, "arm"), "mtp4"),
                (triple + ("blocks", 0, "proposals"), [1, 2, 3]),
                (triple + ("blocks", 0, "gather_ns"), 10**12),
                (triple + ("blocks", 0, "gather_ns"), True),
                (triple + ("draft_dispatches",), 0), (triple + ("start_ns",), 1),
                (pair + ("state_sha256",), "b"*64), (pair + ("teacher", 63), 777),
                (pair + ("blocks", 0, "winners", 1), 666),
                (("weight_bytes",), 1), (("backend",), "cpu"), (("full",), 17),
                (("seed",), True), (("draft_rows",), 248320), (("setup_ns",), 10**16),
                (("mtp", "teacher", 0), 9), (("mtp", "blocks", 0, "proposals", 1), 1005),
                (("grouped", "state_sha256"), "a"*64), (("mtp", "hidden_sha256"), "b"*64),
                (trial + ("tokens", 3), 400), (trial + ("draft_dispatches",), 3),
                (trial + ("submissions",), 1), (trial + ("tok_s",), 5000),
                (trial + ("queue_ns", 0), 10**10), (trial + ("dispatches",), 1585*64),
                (block + ("cursor",), True), (block + ("committed",), 2),
                (block + ("winners", 0), 400), (block + ("proposals", 0), 401),
                (block + ("prime_ns",), [1]), (block + ("draft_wall_ns",), 10**12),
                (block + ("predict_ns",), [1, 0, 1])]:
            with self.subTest(path=path):
                obj = changed = deepcopy(data)
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    self.validate(changed, report)
