"""Exercise the bottleneck worker ABI without a GPU, model or perf events."""
from array import array
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks.native_runtime import intel_factor as factor, intel_graph as g
from benchmarks.native_runtime import intel_schedule as schedule, intel_worker as worker
from test_intel_factor import matrix, schedule as fixture


class FakeLib:
    def __init__(self, case):
        self.case = case
        self.records = {}
        self.runs = []
        self.controls = []
        self.stamps = 0

    def bs_record(self, engine, variant, count, program):
        self.case.assertIs(engine, self)
        self.case.assertEqual(count, len(program))
        self.case.assertNotIn(variant, self.records)
        self.records[variant] = program
        return 40

    def bs_reset(self, engine, address, length, variant):
        self.case.assertIs(engine, self)
        self.case.assertEqual((address, length), self.case.graph.arena.buffer_info())
        self.runs.append((variant, []))

    def bs_step(self, engine, batch, draft, raw, ids, hidden):
        self.case.assertIs(engine, self)
        self.case.assertEqual((batch, draft, hidden), (1, 0xffffffff, None))
        token, size = struct.unpack_from("<II", raw)
        history = self.runs[-1][1]
        history.append(token)
        self.case.assertEqual(size, len(history))
        # Predictions deliberately disagree with all forced inputs.
        ids[0] = 70000 + size
        return 1000

    def bs_timestamps(self, engine, stamps, count):
        self.case.assertIs(engine, self)
        self.case.assertEqual(count, len(self.records[self.runs[-1][0]]) + 1)
        self.stamps += 1
        stamps[:] = [((1 << 32) - 5 + i) % (1 << 32) for i in range(count)]

    def bs_launch_control(self, engine, launches, wall):
        self.case.assertIs(engine, self)
        self.controls.append(("launch", launches))
        wall[:] = range(100, 111)

    def bs_workset(self, engine, count, indices, op, order, samples):
        self.case.assertIs(engine, self)
        self.controls.append((count, list(indices), op, list(order)))
        samples[:] = range(count, count + 16)
        return int(op == schedule.WIDE66)


class BottleneckWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.lib = FakeLib(self)
        self.graph = SimpleNamespace(arena=array("f", [0, 0]), hidden=2, lookup=3, winners=4)
        gather = SimpleNamespace(scale=0.125, rows=lambda h: struct.pack("<II", h[-1], len(h))
                                 + bytes(worker.FRAME - 8))
        target = worker.Target(self.lib, self.lib, self.graph, gather, (0, 0, 10**9, 16, 32))
        extra = [matrix(f"blk.{i}.{name}", width, rows) for i in range(30)
                 for name, width, rows in (("attn_qkv_gate", 2048, 12288), ("ssm_out", 4096, 2048))]
        target.compact = fixture() + schedule.specialize(extra)[0]
        target.compact.extend((g.ROUTE, 1, 1, 1, [], None) for _ in range(40))
        target.compact.append((g.ARGMAX, 256, 1, 1, [], None))
        target.indices = {name: i for i, (*_, name) in enumerate(target.compact) if name}
        target.routing = {"fused_layers": 40}
        current = worker.commands(self.graph, 1, gather.scale, target.indices, target.compact)
        target.programs = {worker.KV16: current}
        target.labels = {}
        target.record(worker.KV16, current)
        self.target = target
        self.prefix = list(range(200, 264))

    def read(self, name):
        return json.loads((self.output / name).read_text())

    def test_factors_keep_timestamps_and_counters_out_of_timed_trials(self):
        counter = Mock()
        snapshots = []

        def snapshot():
            snapshots.append((len(self.lib.runs), len(self.lib.runs[-1][1])))
            return len(snapshots)

        counter.snapshot.side_effect = snapshot
        counter.delta.side_effect = lambda a, b: [a, b]
        with patch.object(worker.intel_imc, "Counter") as create, patch.object(worker, "sleep") as pause:
            create.return_value.__enter__.return_value = counter
            self.target.factors(self.prefix, self.output)
            pause.assert_called_once_with(1)
        order = [worker.FACTORS[arm][0] for arm in factor.ORDER]
        order.extend(replay for _, replay in worker.FACTORS.values())
        order.append(worker.KV16)
        self.assertEqual(self.lib.runs, [(variant, [worker.SEED, *self.prefix]) for variant in order])
        self.assertEqual(snapshots, [(20, 65), (20, 65), (21, 1), (21, 65)])
        self.assertEqual(self.lib.stamps, 4 * 64)
        factors = self.read("factors.json")
        self.assertEqual(factors["changed"], dict(current=0, shared=120, mixer=81, both=201))
        self.assertEqual([trial["arm"] for trial in factors["trials"]], list(factor.ORDER))
        for trial in factors["trials"]:
            self.assertEqual(trial["inputs"], self.prefix)
            self.assertEqual(trial["tokens"], list(range(70002, 70066)))
        stages = self.read("stages.json")
        self.assertEqual((stages["inputs"], stages["frequency_hz"], stages["timestamp_bits"]),
                         (self.prefix, 10**9, 32))
        original = sum(op == g.MAT for op, *_ in self.target.compact)
        for arm, (variant, replay) in worker.FACTORS.items():
            self.assertIs(self.lib.records[variant], self.lib.records[replay])
            self.assertEqual(sum(c.op == g.MAT for c in self.lib.records[variant]),
                             original + factors["changed"][arm])
            self.assertEqual(len(stages["replays"][arm]["samples"]), 64)
        traffic = self.read("traffic.json")
        self.assertEqual((traffic["idle"], traffic["decode"]), ([1, 2], [3, 4]))
        self.assertEqual(traffic["trial"]["inputs"], self.prefix)

    def test_forced_trace_wraps_and_aggregates_equal_labels(self):
        variant, replay = worker.FACTORS["current"]
        self.target.labels[variant] = factor.labels(self.target.compact)
        trace = self.target.trace(variant, replay, self.prefix)
        self.assertEqual(self.lib.runs, [(replay, [worker.SEED, *self.prefix])])
        self.assertEqual(trace["first_token"], 70001)
        self.assertEqual(trace["dispatches"]["shared_gate"], 40)
        self.assertEqual(trace["dispatches"]["channel_mixer_up"], 81)
        self.assertEqual([s["token"] for s in trace["samples"]], list(range(70002, 70066)))
        for sample in trace["samples"]:
            self.assertEqual(sample["ticks"], trace["dispatches"])
            self.assertEqual(sample["begin_tick"], (1 << 32) - 5)
            self.assertEqual(sample["end_tick"], self.target.counts[variant] - 5)

    def test_controls_pass_real_weight_indices_and_balanced_order(self):
        self.target.controls(self.output)
        result = self.read("controls.json")
        self.assertEqual(result["launch_ns"], list(range(100, 111)))
        self.assertEqual(self.lib.controls[0], ("launch", self.target.counts[worker.KV16]))
        order = [0, 1, 3, 2, 1, 2, 0, 3, 2, 3, 1, 0, 3, 0, 2, 1]
        self.assertEqual(result["order"], order)
        for i, (stem, (op, _, _, count)) in enumerate(factor.WORKSETS.items(), start=1):
            indices = [self.target.indices[f"blk.{j}.{stem}.weight"] for j in range(count)]
            self.assertEqual(self.lib.controls[i], (count, indices, op, order))
            self.assertEqual(result["worksets"][stem], dict(indices=indices, equal=op == schedule.WIDE66,
                                                            samples_ns=list(range(count, count + 16))))

    def test_controls_reject_duplicated_planes(self):
        ids = self.target.indices
        ids["blk.1.hc_ffn_up.weight"] = ids["blk.0.hc_ffn_up.weight"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.target.controls(self.output)
        self.assertFalse((self.output / "controls.json").exists())
