"""Exercise the real grouping pass and validate a complete synthetic crossover."""
from array import array
import ctypes as ct
from itertools import count, permutations
import json
from pathlib import Path
import random
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_reuse as reuse, intel_reuse_session as session
from benchmarks.native_runtime import intel_worker as w, intel_oracle as oracle
from benchmarks.native_runtime.decode_session import read_result
from benchmarks.native_runtime.intel_session_decode import replay_stats


class GroupKernel(unittest.TestCase):
    def test_gpu_grouping_against_independent_reconstruction(self):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        source = (root / "io.cl").read_text()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "groups.c").write_text("""
typedef unsigned int uint;
#define kernel
#define global
#define get_local_id(axis) lane
static uint lane, prefix, scans;
static uint work_group_scan_exclusive_add(uint flag) {
    uint prior = prefix;
    prefix += flag;
    ++scans;
    return prior;
}
""" + source[source.index("kernel void expert_groups("):] + """
uint test(float *a, uint *out, uint slots, uint compact) {
    const uint p[32] = {3, 0, slots, [20] = compact};
    prefix = scans = 0;
    for (lane=0; lane<32; ++lane) expert_groups(a, p, out);
    return scans;
}
""")
            lib = path / "groups.so"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2", "-fPIC",
                            "-shared", str(path / "groups.c"), "-o", str(lib)], check=True, timeout=30)
            run = ct.CDLL(str(lib)).test
            run.argtypes, run.restype = [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint32], ct.c_uint32
            rng = random.Random(165)
            sentinel = 0xffffffff
            for slots, compact in ((0, 0), (8, 0), (25, 0), (40, 0), (16, 1), (32, 2), (24, 2)):
                out = (ct.c_uint32*65)(*[sentinel]*65)
                self.assertEqual(run(None, out, slots, compact), 0)
                self.assertEqual(list(out), [sentinel]*65)

            def check_compact(ids):
                slots = len(ids)
                src = (ct.c_float*(slots+3))(0, 0, 0, *ids)
                out = (ct.c_uint32*65)(*[sentinel]*65)
                self.assertEqual(run(src, out, slots, 1), 32)
                leaders = dict.fromkeys(expert for expert in ids if 0 <= expert < 256)
                words = []
                for expert in leaders:
                    members = [i for i, value in enumerate(ids) if value == expert]
                    words.append(sum((i+1) << (8*j) for j, i in enumerate(members)))
                expected = [expert if 0 <= expert < 256 else 256 for expert in ids] + [sentinel]*(32-slots)
                expected += words + [0]*(slots-len(words))
                expected += [sentinel]*(33-slots)
                self.assertEqual(list(out), expected)

            for slots in (24, 32):
                for unique in range(8, slots+1):
                    check_compact([i % unique for i in range(slots)])
                check_compact([-1]*slots)
                check_compact([i if i % 3 else -1 for i in range(slots)])
            blocks = []
            for block in range(16):
                records = []
                for layer in range(40):
                    pool = (8, 12, 32, 256)[(block+layer) % 4]
                    ids = sum((rng.sample(range(pool), 8) for _ in range(4)), [])
                    src = (ct.c_float*35)(0, 0, 0, *ids)
                    check_compact(ids[:24])
                    check_compact(ids)
                    for slots in (16, 24, 32):
                        out = (ct.c_uint32*65)(*[sentinel]*65)
                        self.assertEqual(run(src, out, slots, 0), 0)
                        expected = [sentinel]*65
                        expected[:slots] = ids[:slots]
                        expected[32:32+slots] = [0]*slots
                        for expert in set(ids[:slots]):
                            members = [i for i, e in enumerate(ids[:slots]) if e == expert]
                            expected[32+members[0]] = sum((i+1) << (8*j) for j, i in enumerate(members))
                        self.assertEqual(list(out), expected)
                    records.extend(out[:64])
                blocks.append(records)
            stats = reuse.summarize(blocks, [[64, 67]*128 for _ in range(40)])
            self.assertEqual(stats["assignments"], 20480)
            self.assertTrue(all(n > 0 for n in stats["fanout"].values()))


class Session(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.graph = SimpleNamespace(arena=array("f", [0]*5), state_spans=((2, 3),))
        self.reads = 0
        self.now = 0
        self.variant = None
        self.lib = SimpleNamespace(bs_reset=self.reset, bs_step=self.step, bs_routes=self.capture,
                                   bs_timestamps=self.timestamps, bs_state=self.state)
        gather = SimpleNamespace(rows=lambda history: bytes(w.FRAME))
        self.gpu = w.Target(self.lib, None, self.graph, gather, (0, 0, 10**9, 32, 32))
        self.gpu.counts = {w.ORACLE4: 1585}
        self.gpu.labels = {w.KV16: ["expert_gate_up"]*40 + ["other"]*1545}
        for arm in session.GROUPED:
            timed, traced = w.VERIFY_LISTS[arm]
            self.gpu.counts[timed] = 1625
            self.gpu.labels[traced] = self.gpu.labels[w.KV16] + ["expert_groups"]*40
        self.ids = list(range(100, 165))

    def reset(self, engine, address, n, variant):
        self.variant = variant
        self.pos = 0

    def step(self, engine, batch, draft, raw, ids, hidden):
        self.assertEqual(batch, 4 if self.pos else 1)
        self.assertEqual(len(raw), batch*w.FRAME)
        for i in range(batch):
            ids[i] = self.ids[self.pos]
            self.pos += 1
        return 2000

    def timestamps(self, engine, stamps, n):
        self.assertEqual(n, 1586 if self.variant == w.TRACE_ORACLE4 else 1626)
        stamps[:] = range(self.now, self.now+n)
        self.now += 2000

    def capture(self, engine, record, n):
        self.assertEqual((self.variant, n), (w.TRACE_REUSE, 2560))
        self.reads += 1
        record[:] = (list(range(32))+list(range(1, 33)))*40

    def state(self, engine, offset, n):
        self.assertEqual((self.pos, offset, n), (65, 2, 3))
        return self.graph.arena.buffer_info()[0]+8

    def simulate(self):
        trial = self.gpu.oracle_trial
        routes = []
        with patch.object(w, "perf_counter_ns", side_effect=count(10**9, 10**6)):
            ref = trial("quad", self.ids[:-1], trace=True)
            trials = [trial(a, self.ids[:-1]) for a in session.ORDER]
            self.assertEqual(self.reads, 0)
            replays = {a: trial(a, self.ids[:-1], trace=True, routes=routes if a == "both" else None)
                       for a in session.ARMS}
        self.assertEqual(self.reads, 16)
        path = self.root / oracle.FILE
        w.write(path, dict(seed=w.SEED, replays={"quad": ref}))
        self.report = dict(oracle4={"sha256": read_result(path)[1]}, worker_start_ns=1, worker_wall_ns=10**10,
                           frequency_hz=10**9, timestamp_bits=32)
        return dict(method=oracle.METHOD, seed=w.SEED, trials=trials, replays=replays,
                    routes=routes, tiers=[[64, 67]*128 for _ in range(40)])

    def validate(self, data):
        (self.root / session.FILE).write_text(json.dumps(data))
        return session.validate(self.root, self.report, replay_stats)

    def test_schedule_and_counters(self):
        rows = [session.ORDER[i:i+4] for i in range(0, 16, 4)]
        for group in [*rows, *zip(*rows)]:
            self.assertCountEqual(group, session.ARMS)
        self.assertCountEqual([edge for row in rows for edge in zip(row, row[1:])],
                              permutations(session.ARMS, 2))
        checked = self.validate(self.simulate())
        self.assertEqual(checked["overlap"]["unique"], 20480)
        self.assertEqual(checked["speedup_vs_quad"], dict.fromkeys(session.GROUPED, 1.0))

    def test_fail_closed(self):
        data = self.simulate()
        for keys, bad in (
                (("trials", 1, "arm"), "quad"), (("trials", 0, "inputs", 15), 0),
                (("trials", 1, "dispatches"), 1585*16), (("trials", 4, "tok_s"), 40),
                (("trials", 5, "start_ns"), 2), (("trials", 8, "tokens", 5), 0),
                (("routes", 12, 32), 0), (("tiers", 4, 3), 12),
                (("replays", "both", "state_sha256"), "0"*64),
                (("replays", "down", "hidden_sha256"), "0"*64),
                (("replays", "gate_up", "dispatches", "expert_groups"), 39),
                (("replays", "gate_up", "start_ns"), 1)):
            with self.subTest(keys=keys):
                field = data
                for key in keys[:-1]:
                    field = field[key]
                old = field[keys[-1]]
                field[keys[-1]] = bad
                with self.assertRaises(ValueError):
                    self.validate(data)
                field[keys[-1]] = old
        self.report["worker_wall_ns"] = 1
        with self.assertRaises(ValueError):
            self.validate(data)
