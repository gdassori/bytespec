"""Offline checks of B3 transform sharing and recycled projection scratch."""
from array import array
from copy import deepcopy
from math import sqrt
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_intel_reuse

from benchmarks.native_runtime import intel_factor, intel_graph as g, intel_mtp as mtp, intel_reuse, intel_worker as worker
from benchmarks.native_runtime.intel_siblings import share, validate


SHARED = (("ffn_gate_shexp", 512), ("ffn_up_shexp", 512))
RECURRENT = (("attn_qkv_gate", 12288), ("ssm_beta_alpha", 64))
ATTENTION = (("attn_q", 8192), ("attn_k", 512), ("attn_v", 512))
PLE = (("ple_key", 8192), ("ple_value", 2048))


def fixture(group=SHARED, *, batch=3, signed=True, blocks=None, top=80000, layer=17):
    """Exercise the actual recorder's downward scratch allocation."""
    r = object.__new__(g._Recorder)
    r.batch, r.grouped = batch, False
    r.top = r.scratch_floor = top
    r.signs = {2048: [1, -1] * 1024} if signed else {}
    r.arena = array("f", [0, 0])
    r.program, r.blocks, r.persistent, r.tensors = [], {}, {}, {}
    for i, (stem, rows) in enumerate(group):
        name = f"blk.{layer}.{stem}.weight"
        r.tensors[name] = SimpleNamespace(shape=(2048, rows), kind=66, n_bytes=1280 * rows)
        r.blocks[name] = blocks[i] if blocks else 512
        r._dense(name.removesuffix(".weight"), top, 2048, rows)
    return r.program


def replay(ops):
    """Compute FP32 transforms and record every byte read by each matrix.

    Stand-in row writes exercise scratch reuse without loading model weights.
    """
    a = array("f", range(87000))
    a[2:2050] = array("f", [1, -1]) * 1024
    inputs = []
    for op, _, _, _, p, name in ops:
        src, dst, width, size = p[:4]
        v = a[src:src + 3 * width]
        if op == g.HADAMARD:
            if p[4]:
                for i in range(len(v)):
                    v[i] *= a[p[4] + i % width]
            step = 1
            while step < size:
                for base in range(0, len(v), 2 * step):
                    for i in range(base, base + step):
                        x, y = v[i], v[i + step]
                        v[i], v[i + step] = x + y, x - y
                step *= 2
            scale = 1 / sqrt(size)
            v = array("f", (x * scale for x in v))
        else:
            inputs.append((name, v.tobytes()))
            v = array("f", range(-dst, -dst + 3 * size))
        a[dst:dst + len(v)] = v
    return inputs, a.tobytes()


class SiblingTests(unittest.TestCase):
    def test_same_inputs_and_complete_arena(self):
        for group in (SHARED, RECURRENT, ATTENTION, PLE):
            for signed in (False, True):
                with self.subTest(group=group, signed=signed):
                    ops = fixture(group, signed=signed)
                    original = deepcopy(ops)
                    result = share(ops)
                    self.assertEqual(ops, original)
                    self.assertEqual(result[0], ops[-2])
                    self.assertEqual(len(result), 1 + len(group))
                    for m, before in zip(result[1:], ops[1::2], strict=True):
                        self.assertEqual(m, (*before[:4], [ops[-2][4][1], *before[4][1:]], before[5]))
                    self.assertEqual(replay(result), replay(ops))
                    self.assertEqual(share(result), result)
                    result[0][4][1] += 1
                    result[-1][4][0] += 1
                    self.assertEqual(ops, original)

    def test_attention_partial_match(self):
        for blocks in ((512, 512, 128), (128, 512, 512), (512, 128, 512)):
            ops = fixture(ATTENTION, blocks=blocks)
            result = share(ops)
            self.assertEqual(len(result), 6 if blocks[1] == 128 else 5)
            self.assertEqual(replay(result), replay(ops))

    def test_group_boundaries_and_counts(self):
        marker = (intel_reuse.GROUP, 1, 1, 1, [36000, 0, 24], None)
        program = [marker]
        for layer in range(40):
            group = RECURRENT if layer % 4 != 3 else ATTENTION
            program.extend(fixture(group, layer=layer))
            program.extend(fixture(SHARED, layer=layer))
        program.extend(fixture(PLE))
        result = share(program)
        self.assertEqual(len(program) - len(result), 40 + 30 + 20 + 1)
        self.assertEqual(result[0], marker)
        self.assertIsNot(result[0][4], marker[4])
        ops = fixture()
        for split in range(1, len(ops)):
            interrupted = [*ops[:split], marker, *ops[split:]]
            self.assertEqual(share(interrupted), interrupted)

    def test_projection_and_transform_contracts(self):
        for batch in (1, 2, 4):
            ops = fixture(batch=batch)
            self.assertEqual(share(ops), ops)
        for i, cmd in enumerate(fixture()):
            for j in range(len(cmd[4])):
                with self.subTest(command=i, parameter=j):
                    ops = fixture()
                    ops[i][4][j] += 1
                    self.assertEqual(share(ops), ops)
            for j in range(4):
                ops = fixture()
                ops[i] = (*cmd[:j], cmd[j] + 1, *cmd[j + 1:])
                self.assertEqual(share(ops), ops)
        for name in ("blk.16.ffn_up_shexp.weight", "blk.17.ffn_gate_shexp.weight", None):
            ops = fixture()
            ops[3] = (*ops[3][:5], name)
            self.assertEqual(share(ops), ops)
        for bad in (fixture(layer=40), fixture(blocks=(256, 1024)), fixture()[:-1]):
            self.assertEqual(share(bad), bad)
        for block in (0, 513, 4096):
            ops = fixture()
            for h in ops[::2]:
                h[4][3] = block
            self.assertEqual(share(ops), ops)
        for value in (False, 0.0, 1 << 32):
            ops = fixture()
            ops[0][4][5] = value
            self.assertEqual(share(ops), ops)

    def test_source_signs_and_scratch_boundaries(self):
        low = fixture()[-2][4][1]
        for field, width in ((0, 6144), (4, 2048)):
            for start in (1, low - width + 1, low, 79999, g.ARENA_FLOATS - width + 1):
                with self.subTest(field=field, start=start):
                    ops = fixture()
                    for h in ops[::2]:
                        h[4][field] = start
                    self.assertEqual(share(ops), ops)
            ops = fixture()
            for h in ops[::2]:
                h[4][field] = low - width
            self.assertEqual(len(share(ops)), 3)
        ops = fixture()
        for h in ops[::2]:
            h[4][4] = h[4][0] + 6143
        self.assertEqual(share(ops), ops)
        ops = fixture(top=g.ARENA_FLOATS + 1)
        for h in ops[::2]:
            h[4][0] = 4000
        self.assertEqual(share(ops), ops)

    def test_record_widths_shares_only_the_three_short_b3_variants(self):
        # Keep real expert grouping, stage labels and native command packing.
        # Pad with unrelated dispatches to exercise the pinned list budgets.
        ops = {}
        names = {}
        for batch in (2, 3):
            _, program = test_intel_reuse.fixture(batch)
            for i in range(40):
                program.extend(fixture(batch=batch, layer=i))
            program += [(g.MIX, 1, batch, 1, [], None)]*(1582-len(program))
            program.append((g.ARGMAX, 1, batch, 1, [], None))
            for *_, name in program:
                if name is not None:
                    for item in name if isinstance(name, tuple) else (name,):
                        names.setdefault(item, len(names))
            ops[batch] = program
        recordings = {}
        labels = {mtp.KV16: intel_factor.labels(ops[3], batch=3)}
        target = SimpleNamespace(graph=SimpleNamespace(hidden=2, lookup=1000, winners=5000),
                                 indices=names, routing=dict(skipped_groups=1),
                                 labels=labels, gather=SimpleNamespace(scale=1.0),
                                 record=lambda k, v: recordings.setdefault(k, v))

        def optimize(graph, batch):
            return ops[batch], dict(skipped_groups=batch)

        with patch.object(worker, "optimize", optimize), patch.object(worker, "compact_kv", lambda p, batch: p):
            worker.Target.record_widths(target)
        short = {52, 53, 54, 55, 56, 57}
        self.assertEqual(set(recordings), {23, 24, 28} | short)
        self.assertEqual(set(labels), {mtp.KV16, 28, 53, 55, 57})
        for key, program in recordings.items():
            self.assertEqual(len(program), 1585 if key in short else 1625)
        self.assertEqual(bytes(recordings[24]), bytes(recordings[28]))
        for variant in short:
            self.assertEqual(bytes(recordings[52]), bytes(recordings[variant]))
        for trace in (53, 55, 57):
            self.assertEqual(labels[trace], labels[53])
            self.assertEqual(labels[28].count("hadamard") - labels[trace].count("hadamard"), 40)

    def test_reject_invalid_savings_or_changed_stages(self):
        validate(["hadamard", "shared_gate"], ["shared_gate"])
        validate(["shared_gate"], ["shared_gate"])
        for old, new in ((["hadamard"]*92, []), ([], ["hadamard"]),
                         (["shared_up", "shared_gate"], ["shared_gate", "shared_up"])):
            with self.assertRaises(ValueError):
                validate(old, new)
