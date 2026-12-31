"""Synthetic receipts for the fixed-prefix profile and separate controls."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_bottleneck as bench
from benchmarks.native_runtime.intel_session_decode import replay_stats


class BottleneckTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        ref = dict(arm="fp16", inputs=list(range(64)), first_token=1024, tokens=list(range(1, 65)),
                   submissions=64, dispatches=1585*64, elapsed_ns=4*10**9, warm_ns=200,
                   start_ns=10**9, step_ns=[62000000]*64, queue_ns=[61000000]*64, tok_s=16)
        self.report = dict(frequency_hz=10**9, timestamp_bits=36, worker_start_ns=1, worker_wall_ns=100*10**9,
                           kv_replay=dict(sha256=self.write("kv.json", dict(trials=[{}, ref]))),
                           kv_greedy=dict(sha256=self.write("kv-greedy.json", [ref, ref])))
        self.trials = [dict(deepcopy(ref), arm=a, start_ns=(6+5*i)*10**9) for i, a in enumerate(bench.ORDER)]
        self.factors = dict(changed=bench.CHANGES, trials=self.trials)
        samples = [dict(token=i+1, queue_ns=1100, ticks=dict(expert_gate_up=300, other=700),
                        begin_tick=2000*i, end_tick=2000*i+1000) for i in range(64)]
        replay = dict(first_token=1024, wall_ns=150000, dispatches=dict(expert_gate_up=40, other=1545),
                      samples=samples)
        self.stages = dict(frequency_hz=10**9, timestamp_bits=36, inputs=ref["inputs"],
                           replays={a: deepcopy(replay) for a in bench.ARMS})
        off = dict(scope="system_wide_imc", status="disabled", reason="perf_event_open", errno=13)
        self.memory = dict(idle=off, decode=off, trial=dict(ref, arm="current", start_ns=90*10**9))
        order = [bench.ARMS.index(a) for a in bench.ORDER]
        worksets = {k: dict(samples_ns=[1000*(i+1) for i in order], equal=True,
                            indices=list(range(j*40, j*40+count)))
                    for j, (k, (_, _, _, count)) in enumerate(bench.WORKSETS.items())}
        self.probes = dict(launches=1585, launch_ns=[400]*11, order=order, worksets=worksets)

    def write(self, name, data):
        raw = json.dumps(data).encode()
        (self.root / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    def check(self):
        for name, data in zip(bench.FILES, (self.factors, self.stages, self.probes, self.memory)):
            self.write(name, data)
        return bench.validate(self.root, self.report, replay_stats)

    def test_crossed_schedule(self):
        report = self.check()
        self.assertEqual(report["median_tok_s"], dict.fromkeys(bench.ARMS, 16))
        self.assertEqual(report["median_host_ns_per_token"]["both"], 1500000)
        self.assertEqual(report["median_stage_ns"]["current"]["other"], 700)
        self.assertEqual(report["imc"]["decode"]["errno"], 13)
        probes = report["controls"]["worksets"]["ffn_gate_shexp"]
        self.assertEqual(probes["median_ns_per_matrix"]["original_repeated"], 100)
        self.assertEqual(probes["packed_matrix_bytes"], 671744)

    def test_invalid_measurements(self):
        for record, change in (
            (self.factors, {"changed": dict(bench.CHANGES, shared=119)}),
            (self.trials[3], {"arm": "both"}), (self.trials[0], {"inputs": [0]*64}),
            (self.trials[0], {"first_token": 123}), (self.trials[1], {"tokens": [1]*64}),
            (self.trials[1], {"start_ns": 1}), (self.trials[1], {"dispatches": 1584*64}),
            (self.probes, {"launches": 1584}), (self.probes, {"order": [0]*16}),
            (self.probes["worksets"]["ssm_out"], {"indices": [1]*30}),
            (self.stages, {"inputs": [0]*64}), (self.stages, {"frequency_hz": 999}),
            (self.stages["replays"]["shared"]["samples"][-1], {"token": 42}),
            (self.stages["replays"]["mixer"]["samples"][42], {"begin_tick": 100}),
            (self.memory["decode"], {"read_bytes": 1}),
            (self.report, {"worker_wall_ns": 93*10**9}),
        ):
            with self.subTest(change=change), patch.dict(record, change), self.assertRaises(ValueError):
                self.check()

    def test_aggregate_traffic(self):
        events = [dict(pmu=f"uncore_imc_free_running_{i}", event=event, raw=10, unit="MiB",
                       bytes_per_count=64, scale=64/2**20, running_ns=10000, enabled_ns=10000)
                  for i in range(2) for event in ("data_read", "data_write")]
        window = dict(status="ok", scope="system_wide_imc", elapsed_ns=10000, start_ns=1000,
                      read_bytes=1280, write_bytes=1280, read_mib=1280/2**20, write_mib=1280/2**20,
                      events=events)
        self.assertEqual(bench.traffic(window)["read_gb_s"], .128)
        for record, change in ((events[0], {"raw": -1}), (events[0], {"running_ns": 9999}),
                               (events[0], {"unit": "KiB"}), (window, {"read_bytes": 0})):
            with self.subTest(change=change), patch.dict(record, change), self.assertRaises(ValueError):
                bench.traffic(window)
