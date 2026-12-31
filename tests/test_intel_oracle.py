"""Exercise causal oracle frames, independent replay checks and rate accounting."""
from array import array
from copy import deepcopy
import ctypes as ct
from itertools import count
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_intel_route import fixture
from benchmarks.native_runtime import intel_factor, intel_graph as g, intel_oracle as oracle, intel_worker as worker
from benchmarks.native_runtime.decode_session import read_result
from benchmarks.native_runtime.intel_session_decode import replay_stats


class OracleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.graph = SimpleNamespace(arena=array("f", [0]*5), state_spans=((2, 3),))
        self.lib = SimpleNamespace(bs_reset=self.reset, bs_step=self.step,
                                   bs_timestamps=self.timestamps, bs_state=self.state)
        self.target = worker.Target(self.lib, None, self.graph, SimpleNamespace(rows=self.rows),
                                     (0, 0, 10**9, 32, 32))
        self.target.counts = {worker.KV16: 1585, worker.ORACLE4: 1585}
        self.target.labels = {worker.KV16: ["expert_gate_up"] * 40 + ["projection"] * 1545}
        self.ids = list(range(100, 165))
        self.ref = dict(first_token=self.ids[0], tokens=self.ids[1:])

    def rows(self, history):
        return struct.pack("<III", len(history), history[-1], history[-2] if len(history) > 1 else 0) + bytes(worker.FRAME-12)

    def reset(self, engine, address, n, variant):
        self.variant = variant
        self.pos = 0
        self.clock = 2**32 - 5

    def step(self, engine, batch, draft, raw, ids, hidden):
        self.assertEqual(batch, 4 if self.pos and self.variant in (worker.ORACLE4, worker.TRACE_ORACLE4) else 1)
        self.assertEqual(draft, worker.NO_DRAFT)
        self.assertEqual(len(raw), batch * worker.FRAME)
        history = [worker.SEED, *self.ids[:-1]]
        for i in range(batch):
            pos = self.pos
            self.assertEqual(struct.unpack_from("<III", raw, i*worker.FRAME),
                             (pos+1, history[pos], history[pos-1] if pos else 0))
            ids[i] = self.ids[pos]
            if hidden is not None:
                hidden[i*8192] = float(pos)
            self.pos += 1
        return 3000

    def timestamps(self, engine, stamps, n):
        self.assertIn(self.variant, (worker.TRACE_KV16, worker.TRACE_ORACLE4))
        self.assertEqual(n, 1586)
        stamps[:] = range(self.clock, self.clock+n)
        self.clock += n + 7

    def state(self, engine, offset, n):
        self.assertEqual(self.pos, 65)
        self.assertEqual((offset, n), (2, 3))
        return self.graph.arena.buffer_info()[0]+8

    def simulate(self):
        # Keep the mock arena small and supply production span sizes separately.
        with patch.object(worker, "perf_counter_ns", side_effect=count(10**9, 10**6)):
            trials = [self.target.oracle_trial(a, self.ids[:-1]) for a in oracle.ORDER]
            traces = {a: self.target.oracle_trial(a, self.ids[:-1], trace=True) for a in oracle.WIDTHS}
        spans = []
        at = 50000
        for size in [65*8192] + [6*8192, 4*4096*128]*30 + [65*512]*20:
            spans.append([at, size])
            at += size+100
        data = dict(method=oracle.METHOD, seed=worker.SEED, trials=trials,
                    replays=traces, state_spans=spans)
        def control(name, record):
            path = self.root / name
            worker.write(path, record)
            return read_result(path)[1]
        greedy = control("kv-greedy.json", [self.ref]*2)
        traffic = control("traffic.json", {"trial": dict(start_ns=1, elapsed_ns=2)})
        self.report = dict(kv_greedy={"sha256": greedy},
                           bottleneck={"sha256": {"traffic.json": traffic}},
                           worker_start_ns=1, worker_wall_ns=10**10, timestamp_bits=32, frequency_hz=10**9)
        return data

    def validate(self, data):
        (self.root / oracle.FILE).write_text(json.dumps(data))
        return oracle.validate(self.root, self.report, replay_stats)

    def test_oracle_records_real_four_position_route_and_activation_labels(self):
        graph = fixture(batches=g.BATCHES)
        graph.hidden, graph.lookup, graph.winners = 2, 32770, 40962
        graph.state_spans = ()
        for batch, program in zip(g.BATCHES, graph.programs, strict=True):
            program.append((g.SWIGLU, 4, batch, 1, [1, 2, 3, 512, 512], None))
            program *= 40
            for layer in range(10):
                k = 50000 + 2*layer*65*512
                v = k + 65*512
                program.append((g.ROTATE, 18, batch, 1, [1, 2, 3, 4, 5, 6, k, v, 256, 16, 2, 64, 7, 8], None))
                program.append((g.ATTENTION, 16, batch, 1, [6, 1, k, v, 9, 256, 16, 2], None))
            program.append((g.ARGMAX, 256, batch, 1, [], None))
        target = self.target
        target.graph = graph
        target.gather.scale = 0.25
        target.indices = {name: i for i, (*_, name) in enumerate(graph.programs[0]) if name}
        serial, target.routing = worker.optimize(graph, 1)
        target.labels[worker.KV16] = intel_factor.labels(serial)
        recorded = []

        def record(engine, variant, length, commands):
            recorded.append(variant)
            self.assertEqual(length, len(serial)+2)
            self.assertEqual([op.y for op in commands if op.op == g.SWIGLU], [32, 4]*40)
            return 40

        self.lib.bs_record = record
        with patch.object(target, "oracle_trial", return_value={}):
            target.oracle(self.ref, self.root)
        self.assertEqual(recorded, [worker.ORACLE4, worker.TRACE_ORACLE4])

    def test_equal_work_with_four_times_fewer_submissions(self):
        data = self.simulate()
        checked = self.validate(data)
        self.assertEqual(checked["state_bytes"], 262348800)
        for trial in data["trials"]:
            steps = 64 if trial["arm"] == "serial" else 16
            self.assertEqual(trial["submissions"], steps)
            self.assertEqual(trial["dispatches"], 1585*steps)
            self.assertEqual(trial["tok_s"], 64e9/trial["elapsed_ns"])
        self.assertAlmostEqual(checked["speedup"], 129/33)

    def test_bad_prefix_draft_state_or_accounting(self):
        sample = self.simulate()
        for path, replacement in (
                (("method",), "greedy"), (("seed",), 0), (("trials", 1, "arm"), "serial"),
                (("trials", 1, "tokens", 2), 1), (("trials", 1, "inputs", 1), 0),
                (("trials", 1, "submissions"), 64), (("trials", 1, "dispatches"), 64*1585),
                (("trials", 1, "start_ns"), 1), (("trials", 1, "tok_s"), 2.6),
                (("state_spans", 1, 0), 4), (("state_spans", 2, 1), 20),
                (("state_spans", 1, 1), 5*8192), (("state_spans", 2, 1), 3*4096*128),
                (("state_spans", -1, 0), 66*1024**2 - 65*512 + 1),
                (("replays", "quad", "start_ns"), 2), (("replays", "quad", "state_sha256"), "0"*64),
                (("replays", "quad", "hidden_sha256"), "0"*64),
                (("replays", "quad", "tokens", 0), 0),
                (("replays", "quad", "samples", 2, "token"), 0),
                (("replays", "serial", "samples", 0, "end_tick"), 99)):
            with self.subTest(path=path):
                data = deepcopy(sample)
                field = data
                for key in path[:-1]:
                    field = field[key]
                field[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    self.validate(data)
        self.report["worker_wall_ns"] = 123
        with self.assertRaises(ValueError):
            self.validate(sample)
