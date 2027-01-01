"""Native MTP controller and graph binding tests."""
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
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
from benchmarks.native_runtime.intel_session_decode import replay_stats
from benchmarks.native_runtime.intel_mtp_diagnostics import summarize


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
        target.counts.update(dict.fromkeys(mtp.QUADS.values(), 1625))
        target.counts[mtp.QUAD_BOTH] = target.counts[mtp.TRIPLE_BOTH] = 1625
        short = (mtp.TRIPLE_QKV_PLANES, mtp.TRIPLE_SELECTIVE4)
        target.counts.update(dict.fromkeys(short, 1625-91))
        short_traces = (mtp.TRACE_QKV_PLANES, mtp.TRACE_SELECTIVE4)
        target.info = [0, 0, 10**9, 32, 36]
        target.labels = {k: ["expert_gate_up"]*40 + ["expert_groups"]*40 + ["other"]*1134 +
                            ["hadamard"]*(320 if k in short_traces else 411)
                         for k in (*mtp.TRACES.values(), *mtp.QUAD_TRACES.values())}
        target.gather.token_row = lambda token: struct.pack("<I", token).ljust(1280, b"\0")
        target.bytes = 1_524_453_376 + 40*256*(2*512*16*33 + 2048*4*50)
        target.gather.rows_into = lambda h, out: out.__setitem__(slice(None), self.base.frame(h))
        target.gather.token_row_into = lambda t, out: out.__setitem__(slice(None), target.gather.token_row(t))
        self.buffers = {target.engine: (ct.c_ubyte*(4*worker.FRAME))(), 123: (ct.c_ubyte*1280)()}
        lib = target.lib
        lib.bs_frames = self.frames
        lib.bs_step = self.seed
        lib.bs_routes = self.routes
        self.recordings = []
        lib.bs_reset = self.reset_target
        lib.bs_verify4 = self.verify
        lib.bs_timestamps = self.timestamps
        lib.bs_create = self.create
        lib.bs_destroy = lambda *_: None
        lib.bs_mtp_reset = self.reset
        self.quad_resets = []
        self.global_resets = []

        def reset_global(engine, address, size):
            self.global_resets.append(self.recordings[-1])
            self.reset(engine, address, size)
            self.global_norm = True

        lib.bs_mtp_reset_global = reset_global

        def reset_quad(engine, address, size, mode):
            self.assertEqual(mode, 1)
            self.quad_resets.append(self.recordings[-1])
            self.reset(engine, address, size)

        lib.bs_mtp_reset_mode = reset_quad
        lib.bs_mtp_record_both = lambda engine, prime, count, cmds: count-1
        lib.bs_mtp_step = self.step
        lib.bs_mtp_corrected = self.corrected
        self.anchor_calls = []
        lib.bs_mtp_rank = self.rank
        lib.bs_mtp_record = lambda engine, prime, count, cmds: count
        lib.bs_weight = lambda *_: mtp.PACKED_BYTES
        lib.bs_signed_bytes = lambda engine: 592_478_208 if engine == target.engine else 0
        self.reset()
        self.mode = "mixed"

    def frames(self, engine, size):
        expected = mtp.ROW_BYTES
        if engine == self.target.engine:
            quad = self.recordings[-1] in (mtp.QUAD_BOTH, *mtp.QUAD_TRACES.values())
            expected = (4 if quad else 3)*worker.FRAME
        self.assertEqual(size, expected)
        self.assertLessEqual(size, ct.sizeof(self.buffers[engine]))
        return ct.addressof(self.buffers[engine])

    def seed(self, engine, width, draft, raw, ids, hidden):
        if not isinstance(raw, bytes):
            self.assertEqual(ct.addressof(raw), ct.addressof(self.buffers[engine]))
            raw = bytes(raw[:worker.FRAME])
        return self.base.step(engine, width, draft, raw, ids, hidden)

    def routes(self, engine, record, count):
        self.assertIn(self.recordings[-1], (*mtp.TRACES.values(), *mtp.QUAD_TRACES.values()))
        self.assertEqual(count, 2560)
        # The second token leaves eight holes before the next live leaders.
        # Require genuine compaction even when only three tokens are traced.
        ids = list(range(8))*2 + [0, *range(8, 15)]
        if self.recordings[-1] in mtp.QUAD_TRACES.values():
            ids.extend([0, *range(15, 22)])
        groups = [0]*len(ids)
        for expert in set(ids):
            slots = [i for i, value in enumerate(ids) if value == expert]
            groups[slots[0]] = sum((slot+1) << (8*j) for j, slot in enumerate(slots))
        if self.recordings[-1] not in (mtp.TRACE_BASE3, mtp.TRACE_QUAD_DELTA):
            groups.sort(key=lambda word: word == 0)
        padding = [0xffffffff]*(32-len(ids))
        record[:] = (ids+padding+groups+padding)*40

    def create(self, hidden, winners, info):
        info[:] = self.target.info
        return 123

    def verify(self, engine, batch, proposal, raw, *args):
        if self.recordings[-1] in (*mtp.TRIPLES.values(), *mtp.TAIL_LISTS.values()):
            self.assertNotIsInstance(raw, bytes)
        if not isinstance(raw, bytes):
            self.assertEqual(ct.addressof(raw), ct.addressof(self.buffers[engine]))
            raw = bytes(raw[:batch*worker.FRAME])
        self.previous_start = self.base.position-1
        duration = self.base.verify(engine, batch, proposal, raw, *args)
        if self.recordings[-1] in mtp.TRACES.values():
            self.assertEqual(batch, 3)
            return len(self.target.labels[self.recordings[-1]])
        if self.recordings[-1] in mtp.QUAD_TRACES.values():
            self.assertEqual(batch, 4)
            return 1625
        return duration

    def timestamps(self, engine, stamps, count):
        self.assertIn(self.recordings[-1], (*mtp.TRACES.values(), *mtp.QUAD_TRACES.values()))
        self.assertEqual(count, len(self.target.labels[self.recordings[-1]]) + 1)
        stamps[:] = range(self.clock, self.clock+count)
        self.clock += count

    def reset_target(self, engine, address, length, variant):
        self.clock = 0
        self.previous_start = None
        self.recordings.append(variant)
        self.base.reset()

    def reset(self, *args):
        self.kv = []
        self.global_norm = False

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
            if self.mode == "mixed" and self.global_norm:
                # Alter both teacher and speculative proposals to move block boundaries.
                correct = pos % 4 != 1
            if self.mode == "pairs":
                correct = pos % 2 == 0
            self.last = self.base.tokens[pos+1] if correct else 999
            ct.cast(result, ct.POINTER(mtp.U))[0] = self.last
            ct.memset(ct.addressof(output), 101+pos, ct.sizeof(mtp.HC))
        return 1

    def corrected(self, engine, pos, row, hc, result, output, verified, predicted):
        self.assertEqual(self.recordings[-1], mtp.TRIPLE_BOTH)
        self.assertIsNotNone(self.previous_start)
        self.assertEqual(pos, self.base.position)
        self.assertEqual(bytes(verified), bytes([self.previous_start+1])*ct.sizeof(mtp.HC))
        self.assertEqual(bytes(predicted), bytes([self.previous_start+101])*ct.sizeof(mtp.HC))
        self.anchor_calls.append((self.previous_start, pos))
        duration = self.step(engine, pos, 0, row, hc, result, output)
        # Force a different causal path to exercise variable block counts.
        if self.mode == "mixed":
            self.last = self.base.tokens[pos+1]
            ct.cast(result, ct.POINTER(mtp.U))[0] = self.last
        return duration

    def rank(self, engine, pos, proposal, target):
        self.profile_history = self.target.history.copy()
        self.assertEqual(self.recordings[-1], mtp.TRACES["qkv_planes"])
        self.assertEqual((engine, pos+1), (123, len(self.kv)))
        self.assertEqual(proposal, self.last)
        self.assertEqual(target, self.base.tokens[pos+1])
        if proposal == target:
            return 1
        if self.mode == "none" and target == 71:
            return 0
        return (2, 3, 8, 9, mtp.DRAFT_ROWS)[pos % 5]

    def control_report(self):
        control, report = self.base.record()
        prior = self.base.root / "reuse4.json"
        rows = json.loads(prior.read_text())
        rows["tiers"] = [[67]*256 for _ in range(40)]
        rows["replays"]["both"]["dispatches"] = dict(expert_gate_up=40, expert_groups=40, other=1134, hadamard=411)
        prior.write_text(json.dumps(rows))
        report["reuse4"]["sha256"] = sha256(prior.read_bytes()).hexdigest()
        report.update(frequency_hz=10**9, timestamp_bits=36)
        report["lookup4"] = self.base.validate(control, report)
        self.recordings.clear()
        return report

    def record(self):
        report = self.control_report()
        with patch("benchmarks.native_runtime.intel_mtp_graph.build", return_value=fixture()):
            data = mtp.run(self.target, None, SimpleNamespace(fileno=lambda: 0), worker.Command)
        report["worker_wall_ns"] = perf_counter_ns() - report["worker_start_ns"]
        return data, report

    def validate(self, data, report):
        path = self.base.root / session.FILE
        path.write_text(json.dumps(data))
        return session.validate(self.base.root, report, replay_stats)

    def test_triple_williams_order_and_native_lists(self):
        arms = ("base", "qkv_planes", "qkv_quad", "selective4")
        self.assertEqual(tuple(mtp.TRIPLES), arms)
        self.assertEqual(tuple(mtp.TRACES), arms)
        self.assertEqual(tuple(mtp.TRIPLES.values()), (24, 54, 54, 52))
        self.assertEqual(tuple(mtp.TRACES.values()), (28, 55, 55, 53))
        self.assertEqual(len(mtp.TRIPLE_ORDER), 32)
        self.assertEqual(mtp.TRIPLE_ORDER[16:], mtp.TRIPLE_ORDER[:16][::-1])
        rows = [mtp.TRIPLE_ORDER[i:i+4] for i in range(0, 16, 4)]
        for line in (*rows, *zip(*rows)):
            self.assertCountEqual(line, arms)
        self.assertCountEqual((pair for row in rows for pair in zip(row, row[1:])),
                              permutations(arms, 2))
        depth = ("fp16", "mtp2", "mtp3", "mtp4")
        cycle = tuple(depth[(i+j) % 4] for i in range(4) for j in (0, 1, 3, 2))
        self.assertEqual(mtp.DEPTH_ORDER, cycle + cycle[::-1])

    def test_opt_in_quad_ingress_records_both_lists(self):
        graph = fixture()
        draft = mtp.Draft(self.target.lib, 123, graph, self.target.gather)
        core = SimpleNamespace(fileno=lambda: 1)
        with self.assertRaisesRegex(ValueError, "not recorded"):
            draft.reset(quad=True)
        calls = []
        lib = self.target.lib
        lib.bs_mtp_record_both = lambda engine, prime, count, program: (
            calls.append((engine, prime, count, bytes(program))) or count-1)
        self.assertEqual(draft.prepare(core, worker.Command, quad=True), mtp.PACKED_BYTES)
        self.assertEqual([(e, p, n) for e, p, n, _ in calls],
                         [(123, 0, mtp.FULL), (123, 1, mtp.PRIME)])
        self.assertEqual(calls[0][3], calls[1][3])
        resets = []
        lib.bs_mtp_reset_mode = lambda *args: resets.append(args)
        with self.assertRaisesRegex(ValueError, "paired ingress"):
            draft.reset(quad=True, global_norm=True)
        draft.reset(direct=True, quad=True)
        self.assertEqual(resets, [(123, *graph.arena.buffer_info(), 1)])
        self.assertEqual(ct.addressof(draft.row), ct.addressof(self.buffers[123]))
        draft.reset()
        self.assertIsNone(draft.row)
        self.assertEqual(len(resets), 1)

    def test_triple_direct_staging(self):
        draft = mtp.Draft(self.target.lib, 123, fixture(), self.target.gather)
        draft.prepare(SimpleNamespace(fileno=lambda: 1), worker.Command, quad=True)
        for arm, variant in mtp.TRIPLES.items():
            with self.subTest(arm=arm):
                mtp.decode(self.target, draft, arm=arm)
                self.assertEqual(self.recordings[-1], variant)
                self.assertEqual(ct.addressof(draft.row), ct.addressof(self.buffers[draft.engine]))

    def test_rebuild_and_greedy_parity(self):
        for mode in ("all", "mixed", "none"):
            self.mode = mode
            with self.subTest(mode=mode):
                self.anchor_calls.clear()
                self.quad_resets.clear()
                self.global_resets.clear()
                data, report = self.record()
                result = self.validate(data, report)
                self.assertEqual(self.quad_resets, [mtp.TRIPLE_QKV_PLANES]*9)
                self.assertEqual(self.global_resets, [mtp.TRIPLE_QKV_PLANES]*10)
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
                self.assertEqual(mtp.VARIANTS[3], 24)
                self.assertEqual(result["triple"]["profiles"]["signed_bytes"], 592_478_208)
                self.assertEqual(data["method"], "causal_mtp3_qkv_norm_fp16")
                self.assertEqual(result["method"], data["method"])
                self.assertEqual(set(data), {"method", "profiles", "mirror_profiles", "ranking", "matrix_bytes",
                                            "signed_bytes", "seed", "backend", "draft_rows",
                                            "weight_bytes", "full", "prime", "setup_ns", "trials",
                                            "grouped", "mtp", "depth", "triple", "norm", "norm_sha256",
                                            "shared_transforms"})
                self.assertEqual(set(result), {"method", "sha256", "tok_s", "median_tok_s", "speedup",
                                               "teacher_matches", "mtp", "times", "depth", "triple",
                                               "proposal_ranks", "norm", "norm_sha256"})
                self.assertEqual(set(result["norm_sha256"]), {"hc_attn_norm", "hc_ffn_norm", "nextn.hnorm"})
                self.assertEqual(result["norm_sha256"], data["norm_sha256"])
                self.assertEqual(tuple(t["arm"] for t in data["trials"]), mtp.ORDER)
                self.assertEqual(tuple(t["arm"] for t in data["depth"]["trials"]), mtp.DEPTH_ORDER)
                self.assertEqual(tuple(data["depth"]["replays"]), ("mtp2", "mtp3", "mtp4"))
                self.assertEqual(tuple(t["arm"] for t in data["triple"]["trials"]), mtp.TRIPLE_ORDER)
                self.assertEqual(tuple(data["triple"]["replays"]), tuple(mtp.TRIPLES))
                self.assertEqual(tuple(data["profiles"]), tuple(mtp.TRACES))
                mirror = ("selective4", "qkv_quad", "qkv_planes")
                self.assertEqual(tuple(data["mirror_profiles"]), mirror)
                mirrored = result["triple"]["profiles"]["mirror"]
                for section in ("median_stage_ns", "replay_clocks"):
                    self.assertEqual(tuple(mirrored[section]), mirror)
                for arm in mirror:
                    self.assertEqual(mirrored["median_stage_ns"][arm]["expert_groups"], 40)
                    self.assertEqual(mirrored["replay_clocks"][arm]["wall_ns"],
                                     data["mirror_profiles"][arm]["wall_ns"])
                self.assertEqual(set(result["proposal_ranks"]), {"mtp3", "mtp4"})
                # Pin every reset so an omitted section cannot still consume device time.
                initial = {"fp16": 4, "lookup": 14, "grouped": 18, "mtp": 18}
                widths = {"fp16": 4, "mtp2": 23, "mtp3": 24, "mtp4": 18}
                order = [initial[arm] for arm in (*mtp.ORDER, "grouped", "mtp")]
                order.extend(widths[arm] for arm in (*mtp.DEPTH_ORDER, *mtp.WIDTHS))
                order.extend(mtp.TRIPLES[arm] for arm in (*mtp.TRIPLE_ORDER, *mtp.TRIPLES))
                order.extend(mtp.TRACES.values())
                order.extend((53, 55, 55))
                order.extend([mtp.TRIPLE_QKV_PLANES] * 18)
                self.assertEqual(self.recordings, order)
                self.assertEqual(self.anchor_calls, [])
                triple = result["triple"]
                controls = ("base", "selective4")
                self.assertEqual({k for k in triple if k.startswith("speedup_vs_")},
                                 {"speedup_vs_"+name for name in controls})
                rates = triple["median_tok_s"]
                for name in controls:
                    self.assertEqual(triple["speedup_vs_"+name],
                                     {arm: rates[arm]/rates[name] for arm in mtp.TRIPLES})
                for arm, width in (("mtp3", 3), ("mtp4", 4)):
                    ranks = result["proposal_ranks"][arm]
                    self.assertEqual(len(ranks), width-1)
                    self.assertEqual(sum(r["top1"] for r in ranks), depth["stats"][arm]["accepted"])
                    self.assertEqual(ranks[0]["eligible"], len(data["depth"]["replays"][arm]["blocks"]))
                    for i, row in enumerate(ranks[1:]):
                        self.assertEqual(row["eligible"], ranks[i]["top1"])
                    if mode == "none":
                        self.assertGreater(ranks[0]["outside"], 0)
                        self.assertEqual(ranks[1]["eligible"], 0)
                        self.assertTrue(0 < ranks[0]["top2"] < ranks[0]["top4"] < ranks[0]["top8"])
                    if mode == "all":
                        self.assertTrue(all(r["top1"] == 64//width for r in ranks))
                traffic = triple["profiles"]["active_weights"]
                self.assertEqual(traffic["routes"]["unique"], traffic["blocks"]*40*15)
                self.assertEqual(traffic["dense_bytes_per_block"], 1_524_453_376)
                self.assertEqual(triple["profiles"]["expert_workgroups"],
                                 dict(direct=traffic["blocks"]*40*24*2560,
                                      compact=traffic["blocks"]*40*12*2560,
                                      paired=traffic["blocks"]*40*12*1280,
                                      down4=traffic["blocks"]*40*12*768,
                                      live_rows=traffic["blocks"]*40*15*2560))
                self.assertEqual(triple["profiles"]["shared_transforms"], 91)
                for arm in mtp.TRIPLES:
                    self.assertEqual(summarize(data, "triple", arm)["timed_trials"], 8)
                    self.assertEqual(triple["stats"][arm], depth["stats"]["mtp3"])
                    self.assertEqual(data["profiles"][arm]["dispatches"]["hadamard"],
                                     411 if arm == "base" else 320)
                    self.assertEqual(len(triple["tok_s"][arm]), 8)
                    self.assertEqual(len(triple["times"][arm]), 8)
                    self.assertEqual(triple["profiles"]["median_stage_ns"][arm]["expert_groups"], 40)
                    self.assertEqual(len(data["profiles"][arm]["samples"]),
                                     len(data["triple"]["replays"][arm]["blocks"]))
                for trial in data["triple"]["trials"]:
                    full, prime = (40, 11) if trial["arm"] == "qkv_quad" else (41, 12)
                    self.assertEqual(trial["draft_dispatches"], sum(
                        full*len(b["proposals"]) + prime*(b["committed"]-1) for b in trial["blocks"]))
                    calls = 1625 if trial["arm"] == "base" else 1534
                    self.assertEqual(trial["dispatches"], calls*traffic["blocks"] +
                                     1585*depth["stats"]["mtp3"]["serial_steps"])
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
                committed = 64-depth["stats"]["mtp3"]["serial_steps"]
                self.assertEqual(self.profile_history, [worker.SEED, *self.base.tokens[:committed]])
                self.assertEqual(self.target.history, [worker.SEED, *self.base.tokens[:64]])
                norm = result["norm"]
                self.assertEqual(mtp.NORM_ARMS, ("qkv_planes", "qkv_global"))
                self.assertEqual(mtp.NORM_ORDER, ("qkv_planes", "qkv_global", "qkv_global", "qkv_planes")*4)
                self.assertEqual(tuple(t["arm"] for t in data["norm"]["trials"]), mtp.NORM_ORDER)
                self.assertEqual(tuple(data["norm"]["replays"]), mtp.NORM_ARMS)
                self.assertEqual(norm["stats"]["qkv_planes"], depth["stats"]["mtp3"])
                for arm in mtp.NORM_ARMS:
                    diagnostic = summarize(data, "norm", arm)
                    self.assertEqual(diagnostic["accepted"], norm["stats"][arm]["accepted"])
                    self.assertEqual(diagnostic["serial_tokens"], norm["stats"][arm]["serial_steps"])
                    self.assertEqual(len(norm["tok_s"][arm]), 8)
                    self.assertEqual(len(norm["times"][arm]), 8)
                    self.assertEqual(norm["speedup_vs_qkv_planes"][arm],
                                     norm["median_tok_s"][arm]/norm["median_tok_s"]["qkv_planes"])
                if mode == "mixed":
                    self.assertNotEqual(norm["stats"]["qkv_planes"], norm["stats"]["qkv_global"])
                    self.assertNotEqual(data["norm"]["replays"]["qkv_global"]["teacher"], data["mtp"]["teacher"])

    def pair_panel(self):
        # Keep the archived pair experiment independent of the live receipt.
        report = self.control_report()
        draft = mtp.Draft(self.target.lib, 123, fixture(), self.target.gather)
        reference = mtp.decode(self.target, draft, arm="mtp3", replay=True)
        full = [(b["cursor"], b["proposals"], b["winners"]) for b in reference["blocks"]]
        previous = reference["start_ns"] + reference["elapsed_ns"]
        self.target.counts.update(dict.fromkeys((mtp.TRIPLE_FIXED, mtp.TRIPLE_DOWN4), 1625-91))
        self.recordings.clear()
        panel = mtp.pair_study(self.target, draft)
        self.assertEqual(mtp.TAIL_ORDER, ("fixed2", "down4_pair", "down4_pair", "fixed2")*4)
        self.assertEqual(mtp.TAIL_LISTS, {"fixed2": 46, "down4_pair": 48})
        self.assertEqual(mtp.TAIL_ARMS, ("fixed2", "down4_pair"))
        self.assertEqual(tuple(t["arm"] for t in panel["trials"]), mtp.TAIL_ORDER)
        self.assertEqual(tuple(panel["replays"]), mtp.TAIL_ARMS)
        self.assertEqual(self.recordings, [mtp.TAIL_LISTS[arm] for arm in (*mtp.TAIL_ORDER, *mtp.TAIL_ARMS)])
        return panel, (self.base.tokens, reference["teacher"], previous, report["oracle4"], full, 91)

    def test_pair_study_requires_both_archived_lists_before_execution(self):
        draft = mtp.Draft(self.target.lib, 123, fixture(), self.target.gather)
        for missing in mtp.TAIL_LISTS.values():
            with self.subTest(missing=missing):
                self.target.counts.update(dict.fromkeys(mtp.TAIL_LISTS.values(), 1534))
                del self.target.counts[missing]
                with self.assertRaisesRegex(ValueError, "Missing archived pair lists"):
                    mtp.pair_study(self.target, draft)
                self.assertEqual(self.recordings, [])

    def test_offline_pair_study_fallbacks(self):
        for mode in ("all", "mixed", "none"):
            self.mode = mode
            with self.subTest(mode=mode):
                panel, args = self.pair_panel()
                tail, previous = session.validate_pair_study(panel, *args)
                last = panel["replays"]["down4_pair"]
                self.assertEqual(previous, last["start_ns"] + last["elapsed_ns"])
                self.assertEqual(tail["stats"]["down4_pair"], tail["stats"]["fixed2"])
                candidate = tail["stats"]["fixed2"]
                self.assertEqual(candidate["pair_steps"], int(mode == "none"))
                self.assertEqual(candidate["serial_steps"], int(mode in ("none", "all")))
                self.assertEqual(candidate["submissions"] + candidate["accepted"], 64)
                for arm in mtp.TAIL_ARMS:
                    self.assertEqual(len(tail["tok_s"][arm]), 8)
                if mode == "none":
                    self.assertEqual(candidate["proposals"], 125)
                    for trial in panel["trials"]:
                        self.assertEqual(trial["dispatches"], 62*1534 + 1625 + 1585)
                        self.assertEqual(trial["blocks"][-1]["committed"], 1)
                        self.assertEqual(trial["blocks"][-1]["prime_ns"], [])

    def test_pair_tail_acceptance_and_invalid_evidence(self):
        self.mode = "pairs"
        panel, args = self.pair_panel()
        result, _ = session.validate_pair_study(panel, *args)
        self.assertEqual(result["stats"]["down4_pair"], result["stats"]["fixed2"])
        self.assertEqual(result["stats"]["fixed2"], dict(
            pair_steps=1, serial_steps=0, proposals=63, accepted=32,
            submissions=32, committed_1_to_3=[0, 32, 0]))
        trials = [t for t in panel["trials"] if t["arm"] == "fixed2"]
        for trial, receipt in zip(trials, result["times"]["fixed2"], strict=True):
            self.assertEqual(receipt["pair_queue_ns"], trial["queue_ns"][-1])
            self.assertEqual(receipt["tail_step_ns"], trial["step_ns"][-1])
            self.assertEqual(trial["dispatches"], 31*1534 + 1625)
            self.assertEqual(trial["draft_dispatches"], 63*mtp.FULL + 32*mtp.PRIME)
            last = trial["blocks"][-1]
            self.assertEqual(last["winners"], trial["tokens"][-2:])
            self.assertEqual(last["proposals"], last["winners"][:1])
            self.assertEqual(len(last["prime_ns"]), 1)

        for path, value in (
                (("trials", 1, "arm"), "fixed2"),
                (("trials", 1, "blocks"), panel["trials"][1]["blocks"][:-1]),
                (("trials", 1, "blocks", -1, "winners"), [1, 2, 3]),
                (("trials", 1, "blocks", -1, "proposals"), [1, 2]),
                (("trials", 1, "blocks", -1, "committed"), 1),
                (("trials", 1, "blocks", -1, "prime_ns"), []),
                (("trials", 1, "blocks", -1, "predict_ns"), [1, 1]),
                (("trials", 1, "draft_dispatches"), 64*mtp.FULL + 32*mtp.PRIME),
                (("trials", 1, "dispatches"), 31*1534 + 1585),
                (("replays", "fixed2", "teacher", -2), 999),
                (("replays", "fixed2", "state_sha256"), "c"*64)):
            with self.subTest(path=path):
                changed = obj = deepcopy(panel)
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    session.validate_pair_study(changed, *args)

        # Even a consistent change to a discarded B3 winner in every
        # candidate trial and replay must disagree with the control.
        for trial in [*panel["trials"], panel["replays"]["down4_pair"]]:
            if trial.get("arm") != "fixed2":
                trial["blocks"][0]["winners"][-1] = 333
        with self.assertRaisesRegex(ValueError, "Changed B3 prefix"):
            session.validate_pair_study(panel, *args)

    def test_reject_changed_discarded_final_winner(self):
        self.mode = "none"
        panel, args = self.pair_panel()
        session.validate_pair_study(panel, *args)
        for trial in [*panel["trials"], panel["replays"]["down4_pair"]]:
            if trial.get("arm") != "fixed2":
                self.assertEqual(trial["blocks"][-1]["committed"], 1)
                trial["blocks"][-1]["winners"][-1] = 333
        with self.assertRaisesRegex(ValueError, "Changed final pair predictions"):
            session.validate_pair_study(panel, *args)

    def test_current_receipt_rejects_archived_pair_panel(self):
        panel, args = self.pair_panel()
        session.validate_pair_study(panel, *args)
        data, report = self.record()
        self.validate(data, report)
        with self.assertRaises(ValueError):
            self.validate(dict(data, tail=panel), report)

    def test_archived_diagnostics_and_correction_anchors(self):
        draft = mtp.Draft(self.target.lib, 123, fixture(), self.target.gather)
        archive = dict(method="causal_mtp3_grouped_fp16", mtp=mtp.decode(self.target, draft, replay=True))
        self.assertEqual(mtp.QUADS, {"op9": 18, "delta16": 32})
        for section, arms in (("delta4", tuple(mtp.QUADS)), ("correction", ("both", "corrected"))):
            first, second = arms
            order = (first, second, second, first)*4
            trials = [mtp.decode(self.target, draft, arm=arm) for arm in order]
            replays = {arm: mtp.decode(self.target, draft, arm=arm, replay=True) for arm in arms}
            archive[section] = dict(trials=trials, replays=replays)
            for arm in arms:
                self.assertEqual(summarize(archive, section, arm)["timed_trials"], 8)
                with self.assertRaises(ValueError):
                    summarize(dict(archive, method=mtp.METHOD), section, arm)
        replays = archive["correction"]["replays"]
        blocks = replays["corrected"]["blocks"]
        expected = [(a["cursor"], b["cursor"]+1) for a, b in zip(blocks, blocks[1:])]
        self.assertEqual(self.anchor_calls, expected*9)
        self.assertNotEqual([b["committed"] for b in blocks],
                            [b["committed"] for b in replays["both"]["blocks"]])

    def test_archived_quad_profiles(self):
        report = self.control_report()
        draft = mtp.Draft(self.target.lib, 123, fixture(), self.target.gather)
        matched = mtp.matched_widths(self.target, draft)
        reference = matched["replays"]["quad_both"]
        profiles = {arm: mtp._profile(self.target, variant, reference)
                    for arm, variant in mtp.QUAD_TRACES.items()}
        data = dict(matched=matched, matrix_bytes=self.target.bytes, quad_profiles=profiles)
        summary, _ = session._profiles(self.base.root, report, data, 0, replay_stats, width=4)
        weights = summary["active_weights"]
        self.assertEqual(weights["routes"]["unique"], weights["blocks"]*40*22)
        self.assertEqual(weights["routes"]["fanout"]["4"], weights["blocks"]*40)
        profiles["quad_both"]["samples"][0]["route_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "Changed expert routes"):
            session._profiles(self.base.root, report, data, 0, replay_stats, width=4)

    def test_matched_widths_direct_staging(self):
        draft = mtp.Draft(self.target.lib, 123, fixture(), self.target.gather)
        del self.target.counts[mtp.QUAD_BOTH]
        with self.assertRaisesRegex(ValueError, "not recorded"):
            mtp.matched_widths(self.target, draft)
        self.target.counts[mtp.QUAD_BOTH] = 1625
        for mode in ("all", "mixed", "none"):
            with self.subTest(mode=mode):
                self.mode = mode
                self.recordings.clear()
                data = mtp.matched_widths(self.target, draft)
                variants = {"both": mtp.TRIPLE_BOTH, "quad_both": mtp.QUAD_BOTH}
                order = (*mtp.MATCHED_ORDER, *mtp.MATCHED_WIDTHS)
                self.assertEqual(self.recordings, [variants[arm] for arm in order])
                self.assertEqual(len(data["trials"]), 16)
                for trial, arm in zip(data["trials"], mtp.MATCHED_ORDER, strict=True):
                    self.assertEqual(trial["arm"], arm)
                    self.assertEqual(trial["tokens"], self.base.tokens[1:])
                    self.assertTrue(all(len(b["proposals"]) == mtp.MATCHED_WIDTHS[arm]-1
                                        for b in trial["blocks"]))
                first, second = (data["replays"][arm] for arm in mtp.MATCHED_WIDTHS)
                for field in ("tokens", "teacher", "state_sha256", "hidden_sha256"):
                    self.assertEqual(first[field], second[field])
                archive = dict(method="causal_mtp3_grouped_fp16", mtp=second, matched=data)
                for arm, width in mtp.MATCHED_WIDTHS.items():
                    self.assertEqual(len(summarize(archive, "matched", arm)["positions"]), width-1)
                    with self.assertRaises(ValueError):
                        summarize(dict(archive, method=mtp.METHOD), "matched", arm)

    def test_prefix_checks_each_list_and_all_hidden_rows(self):
        mtp.check_prefix(self.target, self.base.reference)
        self.assertEqual(self.recordings, [*mtp.TRIPLES.values(), *mtp.TRACES.values(), 35, 34, 33])
        bad = mtp.TRACES["qkv_planes"]
        def corrupt(engine, batch, proposal, raw, ids, hidden, accepted):
            duration = self.verify(engine, batch, proposal, raw, ids, hidden, accepted)
            if self.recordings[-1] == bad:
                hidden[2][29] = 1.0
            return duration

        self.target.lib.bs_verify4 = corrupt
        with self.assertRaisesRegex(ValueError, "qkv_planes list 55 at position 2"):
            mtp.check_prefix(self.target, self.base.reference)

    def test_fourth_hidden_row_is_checked(self):
        def corrupt(engine, batch, proposal, raw, ids, hidden, accepted):
            duration = self.verify(engine, batch, proposal, raw, ids, hidden, accepted)
            if self.recordings[-1] == mtp.TRACE_QUAD_BOTH:
                hidden[3][0] = 1.0
            return duration

        self.target.lib.bs_verify4 = corrupt
        with self.assertRaisesRegex(ValueError, "quad_both list 34 at position 3"):
            mtp.check_prefix(self.target, self.base.reference)

    def test_signed_storage_required(self):
        self.target.lib.bs_signed_bytes = lambda _: 0
        with self.assertRaisesRegex(ValueError, "Unexpected signed U27 allocation"):
            self.record()

    def test_prefix_rejects_changed_winner(self):
        def corrupt(engine, batch, proposal, raw, ids, hidden, accepted):
            duration = self.verify(engine, batch, proposal, raw, ids, hidden, accepted)
            if self.recordings[-1] == mtp.TRIPLES["selective4"]:
                ids[2] += 1
            return duration

        self.target.lib.bs_verify4 = corrupt
        with self.assertRaisesRegex(ValueError, "selective4 list 52 at cursor 0"):
            mtp.check_prefix(self.target, self.base.reference)

    def test_reject_forged_timing_results_or_prefix(self):
        data, report = self.record()
        self.validate(data, report)
        first = mtp.ORDER.index("mtp")
        trial = ("trials", first)
        block = trial + ("blocks", 0)
        triple = ("depth", "trials", mtp.DEPTH_ORDER.index("mtp3"))
        pair = ("depth", "replays", "mtp2")
        qkv_quad = ("triple", "trials", mtp.TRIPLE_ORDER.index("qkv_quad"))
        selective4 = ("triple", "trials", mtp.TRIPLE_ORDER.index("selective4"))
        base = ("triple", "replays", "base")
        norm_trial = ("norm", "trials", 1)
        norm_replay = ("norm", "replays", "qkv_global")
        for path, value in [
                (("method",), "causal_mtp3_qkv_quad_fp16"),
                (("norm_sha256",), None), (("norm_sha256",), {}),
                (("norm_sha256", "extra"), "1"*64), (("norm_sha256", "nextn.hnorm"), "a"*63),
                (("norm_sha256", "hc_attn_norm"), "A"*64), (("norm_sha256", "hc_ffn_norm"), True),
                (("norm_sha256", "nextn.hnorm"), "g"*64),
                (("norm", "trials"), data["norm"]["trials"][:-1]),
                (("norm", "trials", 0, "start_ns"), data["ranking"]["start_ns"]),
                (norm_trial + ("arm",), "qkv_planes"), (norm_trial + ("tokens", 4), 999),
                (norm_trial + ("dispatches",), 1), (norm_trial + ("draft_dispatches",), 1),
                (norm_trial + ("blocks", 2, "proposals", 1), 729),
                (norm_replay + ("blocks", 1, "winners", 2), 705),
                (norm_replay + ("teacher",), data["mtp"]["teacher"]),
                (norm_replay + ("teacher",), []), (norm_replay + ("teacher", 63), False),
                (norm_replay + ("state_sha256",), "a"*64), (norm_replay + ("hidden_sha256",), "b"*64),
                (norm_replay + ("elapsed_ns",), 10**16),
                (("norm", "replays", "qkv_planes", "teacher", 63), 777),
                (("shared_transforms",), -1), (("shared_transforms",), 92),
                (("shared_transforms",), 91.0), (("shared_transforms",), 90),
                (("profiles", "selective4", "dispatches", "hadamard"), 411),
                (("profiles", "selective4", "dispatches", "other"), 1043),
                (("triple", "trials"), data["triple"]["trials"][:-1]),
                (("triple", "replays"), {k: v for k, v in data["triple"]["replays"].items() if k != "selective4"}),
                (("profiles",), {k: v for k, v in data["profiles"].items() if k != "selective4"}),
                (selective4 + ("arm",), "qkv_planes"), (selective4 + ("draft_dispatches",), 1),
                (selective4 + ("blocks", 0, "winners", 2), 911), (selective4 + ("dispatches",), 1),
                (("triple", "replays", "selective4", "teacher", 1), 731),
                (("triple", "replays", "qkv_planes", "extra"), 1),
                (("triple", "replays", "selective4", "state_sha256"), "a"*64),
                (("profiles", "selective4", "samples", 0, "routes"), []),
                (("profiles", "selective4", "samples", 0, "route_sha256"), "f"*64),
                (("profiles", "qkv_planes", "samples", 0, "winners", 2), 745),
                (("profiles", "selective4", "start_ns"), 1),
                (("method",), "causal_mtp3_grouped_fp16"),
                (("method",), "causal_mtp3_selective_fp16"),
                (("mirror_profiles",), {}),
                (("mirror_profiles",), data["profiles"]),
                (("mirror_profiles", "qkv_quad"), data["profiles"]["qkv_quad"]),
                (("mirror_profiles", "qkv_planes", "samples", 0, "route_sha256"), "b"*64),
                (("mirror_profiles", "qkv_quad", "samples", 0, "winners", 2), 909),
                (("mirror_profiles", "qkv_quad", "samples", 0, "cursor"), False),
                (("mirror_profiles", "selective4", "samples", 0, "ticks", "expert_groups"), 0),
                (("mirror_profiles", "qkv_planes", "dispatches", "hadamard"), 411),
                (("mirror_profiles", "selective4", "start_ns"), data["profiles"]["selective4"]["start_ns"]),
                (("ranking", "start_ns"), data["mirror_profiles"]["qkv_planes"]["start_ns"]),
                (("method",), "causal_mtp3_down4_fp16"), (("tail",), {}),
                (("delta4",), {}), (("correction",), {}), (("memory_trials",), []),
                (("matched",), {}), (("quad_profiles",), {}),
                (("depth", "replays", "mtp4", "hidden_sha256"), "a"*64),
                (("depth", "replays", "mtp4", "state_sha256"), "b"*64),
                (("depth", "replays", "mtp4", "teacher", 63), 555),
                (("depth", "replays", "mtp4", "blocks", 0, "winners", 3), 987),
                (("depth", "replays", "mtp4", "blocks", 0, "proposals", 2), 888),
                (("ranking", "start_ns"), 1),
                (("ranking", "elapsed_ns"), 10**15),
                (("ranking", "rows", "mtp3", 0, "cursor"), False),
                (("ranking", "rows", "mtp3", 0, "ranks"), [2, 3]),
                (("ranking", "rows", "mtp4", 0, "ranks"), []),
                (("ranking", "rows", "mtp4", 0, "ranks", 0), 1),
                (("ranking", "rows", "mtp4", 0, "ranks", 0), 4),
                (("ranking", "rows", "mtp4", 0, "ranks", 0), False),
                (("ranking", "rows", "mtp4", 0, "ranks", 0), mtp.DRAFT_ROWS+1),
                (("profiles", "qkv_quad", "samples", 0, "winners", 2), 882),
                (("profiles", "qkv_quad", "samples", 0, "cursor"), False),
                (("profiles", "selective4", "samples", 0, "ticks", "expert_groups"), 0),
                (("profiles", "base", "start_ns"), 1),
                (("profiles", "qkv_quad", "samples", 0, "route_sha256"), "a"*64),
                (("profiles", "qkv_planes", "samples", 0, "route_sha256"), "f"*64),
                (("profiles", "base", "samples", 0, "routes", 0), 999),
                (("matrix_bytes",), 1),
                (("signed_bytes",), 0),
                (("signed_bytes",), 1_407_471_616),
                (("signed_bytes",), 108_822_528),
                (("signed_bytes",), mtp.SIGNED_BYTES*2),
                (("signed_bytes",), float(mtp.SIGNED_BYTES)),
                (("profiles", "base", "dispatches", "other"), 1),
                (qkv_quad + ("draft_dispatches",), data["triple"]["trials"][
                    mtp.TRIPLE_ORDER.index("qkv_planes")]["draft_dispatches"]),
                (qkv_quad + ("arm",), "selective4"), (qkv_quad + ("queue_ns", 0), 10**12),
                (qkv_quad + ("blocks", 0, "winners", 2), 111),
                (qkv_quad + ("blocks", 0, "proposals", 1), 555),
                (base + ("hidden_sha256",), "c"*64), (base + ("teacher", 53), 888),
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

        # A consistent mutation to every discarded control proposal must
        # still disagree with the original three-position rollout.
        norm = data["norm"]
        control = [t for t in norm["trials"] if t["arm"] == "qkv_planes"]
        for row in (*control, norm["replays"]["qkv_planes"]):
            self.assertEqual(row["blocks"][0]["committed"], 1)
            row["blocks"][0]["proposals"][1] = 772
        with self.assertRaisesRegex(ValueError, "MTP rollout changed"):
            self.validate(data, report)
