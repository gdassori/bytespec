"""Exercise rollback from each winner and independently reject false speedups."""
from array import array
from copy import deepcopy
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
import unittest

from benchmarks.native_runtime import intel_lookup as lookup, intel_worker as w
from benchmarks.native_runtime.decode_session import read_result


class LookupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Repeated phrases alternate between an exact continuation and an
        # early mismatch. Each call checks the entire causal history.
        self.tokens = ([70, 71, 2, 3, 4, 5, 6, 70, 71, 2, 3, 4, 7, 70, 71, 1] * 5)[:65]
        self.reference = dict(first_token=self.tokens[0], tokens=self.tokens[1:])
        self.state = (ct.c_uint32 * 2)(110, 120)
        lib = SimpleNamespace(bs_reset=self.reset, bs_step=self.step, bs_verify4=self.verify,
                              bs_state=lambda *_: ct.addressof(self.state))
        graph = SimpleNamespace(arena=array("f", [0, 0]), state_spans=[(2, 2)])
        self.target = w.Target(lib, None, graph, SimpleNamespace(rows=self.frame), None)
        self.target.counts.update({w.KV16: 1585, w.ORACLE4: 1585})

    def reset(self, *args):
        self.position = 0

    @staticmethod
    def frame(history):
        return struct.pack("<65I", *history, *([0] * (65-len(history)))).ljust(w.FRAME, b"\0")

    def step(self, engine, width, draft, raw, ids, hidden):
        self.assertEqual(raw, self.frame([w.SEED, *self.tokens[:self.position]]))
        ids[0] = self.tokens[self.position]
        self.position += 1
        return 1

    def verify(self, engine, batch, proposal, raw, ids, hidden, accepted):
        drafts = list(proposal) if proposal is not None else []
        self.assertEqual(batch, len(drafts)+1)
        self.assertLessEqual(self.position+batch, 65)
        history = [w.SEED, *self.tokens[:self.position]]
        for j in range(batch):
            self.assertEqual(raw[j*w.FRAME:(j+1)*w.FRAME], self.frame(history + drafts[:j]))
            ids[j] = self.tokens[self.position+j]
        n = 1
        while n < batch and drafts[n-1] == ids[n-1]:
            n += 1
        for j in range(n, batch):
            ids[j] = 155
        if hidden is not None:
            for j in range(n):
                ct.memset(ct.addressof(hidden) + j*32768, self.position+j, 32768)
        self.position += n
        ct.cast(accepted, ct.POINTER(ct.c_uint32))[0] = n
        return 1

    def record(self):
        start = perf_counter_ns()
        data = lookup.run(self.target, self.reference)
        wall = perf_counter_ns()-start
        def write(name, record):
            path = self.root / name
            path.write_text(json.dumps(record))
            return read_result(path)[1]
        control = write("kv-greedy.json", [self.reference])
        previous = {"replays": {"both": dict(start_ns=start-2, wall_ns=1)}}
        reuse = write("reuse4.json", previous)
        hidden = sha256(b"".join(bytes([i])*32768 for i in range(1, 65))).hexdigest()
        report = dict(worker_start_ns=start, worker_wall_ns=wall,
                      kv_greedy=dict(sha256=control), reuse4=dict(sha256=reuse),
                      oracle4=dict(state_sha256=sha256(self.state).hexdigest(), hidden_sha256=hidden))
        return data, report

    def validate(self, data, report):
        (self.root / lookup.FILE).write_text(json.dumps(data))
        return lookup.validate(self.root, report)

    def test_longest_latest_and_no_lookahead(self):
        self.assertEqual(lookup.propose([1, 2, 3, 4, 1, 2]), [3, 4, 1])
        self.assertEqual(lookup.propose([1, 2, 3, 4, 5, 1, 2, 9, 8, 7, 1, 2]), [9, 8, 7])
        self.assertEqual(lookup.propose([6, 1, 2, 3, 4, 5, 1, 2, 9, 8, 7, 6, 1, 2]), [3, 4, 5])
        self.assertEqual(lookup.propose([1, 2, 3, 4, 1]), [])
        with self.assertRaises(ValueError):
            lookup.decode(self.target, inject=self.tokens)

    def test_greedy_and_rejection_state(self):
        data, report = self.record()
        result = self.validate(data, report)
        stats = result["lookup"]
        self.assertGreater(stats["accepted"], 0)
        self.assertGreater(stats["proposals"], stats["accepted"])
        self.assertEqual(stats["submissions"]+stats["accepted"], 64)
        self.assertEqual(result["forced"]["committed_1_to_4"], [7, 6, 6, 6])
        self.assertEqual(len(result["tok_s"]["lookup"]), 4)
        self.assertEqual(self.target.history, [w.SEED, *self.tokens[:-1]])

    def test_unique_input_never_uses_future_tokens(self):
        self.tokens = list(range(65))
        self.reference = dict(first_token=0, tokens=self.tokens[1:])
        stats = self.validate(*self.record())["lookup"]
        self.assertEqual((stats["accepted"], stats["serial_steps"]), (0, 64))

    def test_corrupt_receipts(self):
        data, report = self.record()
        self.validate(data, report)
        for path, value in [
                (("trials", 1, "tokens", 40), 155),
                (("trials", 1, "blocks", 0, "proposals", 0), 155),
                (("trials", 1, "blocks", 0, "winners", 0), 155),
                (("trials", 1, "blocks", 0, "committed"), True),
                (("trials", 1, "tok_s"), 1e5), (("trials", 1, "queue_ns"), []),
                (("trials", 1, "dispatches"), 1585), (("trials", 1, "submissions"), 1),
                (("trials", 1, "start_ns"), 10), (("trials", 0, "arm"), "lookup"),
                (("lookup", "hidden_sha256"), "0"*64), (("lookup", "blocks"), []),
                (("forced", "state_sha256"), "0"*64), (("forced", "elapsed_ns"), 10**16),
                (("forced", "blocks", 0, "cursor"), 1), (("forced", "blocks", 1, "committed"), 3)]:
            with self.subTest(path=path):
                obj = changed = deepcopy(data)
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    self.validate(changed, report)
