"""Cross-check expert reuse accounting and the batched routing schedules."""
from array import array
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from benchmarks.native_runtime import intel_factor, intel_graph as g, intel_reuse as reuse
from benchmarks.native_runtime.intel_route import FUSED_GU


def fixture(batch=4):
    slots = 8 * batch
    arena = array("f", [0, 0])
    for parity in (0, 1):
        arena.extend(i // 2 if i % 2 == parity else -1 for i in range(256))
    arena.extend(range(256))
    ops = []
    for layer in range(40):
        prefix = f"blk.{layer}.ffn_"
        names = tuple(prefix + part + ".weight" for part in
                      ("gate_exps", "gate_exps_hi", "up_exps", "up_exps_hi"))
        # Alternate plain and rotated projections. Each layer reuses the
        # same activation storage, while its selector offset is distinct.
        selection = 10000 + layer * 32
        x = 40000 if layer % 2 else 20000
        y = 110000 if layer % 2 else 90000
        ops.append((g.MAT, 256, 1, 1, [20000, 12000, 2048, 256, batch, 1, 4096, 0, 0, 0, 0],
                    prefix + "gate_inp.weight"))
        ops.append((g.ROUTE, 1, batch, 1, [12000, selection, 14000, 256, 8, 1065353216], None))
        if layer % 2:
            ops.append((g.HADAMARD, 4, batch, 1, [20000, x, 2048, 512, 0, 0, 0], None))
        ops.append((FUSED_GU, 512, 1, slots, [x, 50000, 2048, 512, batch, 67, 432, 8, selection,
                                                2, 0, 128, 256, 258, 640, 128, 70000], names))
        ops.append((g.SWIGLU, 4, slots, 1, [50000, 70000, 90000, 512, 512], None))
        if layer % 2:
            ops.append((g.HADAMARD, 1, slots, 1, [90000, y, 512, 512, 0, 0, 0], None))
        ops.append((g.MAT, 2048, 1, slots, [y, 130000, 512, 2048, batch, 64, 160, 8, selection, 514, 1],
                    prefix + "down_exps.weight"))
        ops.append((g.REDUCE, 16, batch, 1, [130000, 14000, 210000, 220000, 230000, 2048, 8], None))
    return SimpleNamespace(arena=arena), ops


class RoutingTests(unittest.TestCase):
    def test_grouped_and_labels(self):
        graph, ops = fixture()
        original = deepcopy(ops)
        grouped = reuse.grouped(ops)
        self.assertEqual([cmd for cmd in grouped if cmd[0] != 93], ops)
        self.assertEqual([cmd for cmd in grouped if cmd[0] == 93],
                         [(93, 1, 1, 1, [10000 + i * 32, i, 32], None) for i in range(40)])
        labels = reuse.labels(grouped)
        self.assertEqual([label for label in labels if label != "expert_groups"], intel_factor.labels(ops, 4))
        self.assertEqual(labels.count("expert_groups"), 40)
        for i, cmd in enumerate(grouped):
            if cmd[0] == g.ROUTE:
                self.assertEqual(labels[i+1:i+3], ["selection", "expert_groups"])
        self.assertEqual(reuse.tiers(graph, ops), [[67, 64]*128]*40)
        grouped[0][4][0] += 1
        self.assertEqual(ops, original)

    def test_narrow_groups_validate_active_slots(self):
        for batch in (2, 3):
            with self.subTest(batch=batch):
                _, ops = fixture(batch)
                grouped = reuse.grouped(ops, batch=batch)
                self.assertEqual([cmd[4] for cmd in grouped if cmd[0] == reuse.GROUP],
                                 [[10000 + layer * 32, layer, 8 * batch] for layer in range(40)])
                labels = reuse.labels(grouped, batch=batch)
                self.assertEqual(labels.count("expert_groups"), 40)
                self.assertEqual(labels.count("expert_swiglu"), 40)
                with self.assertRaises(ValueError):
                    reuse.grouped(ops)
                with self.assertRaises(ValueError):
                    reuse.labels(grouped)
                grouped[2][4][2] = 32
                with self.assertRaises(ValueError):
                    reuse.labels(grouped, batch=batch)
        for batch in (True, 1, 3., 5):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                reuse.grouped(ops, batch=batch)

    def test_reject_wrong_layer_geometry_and_dependencies(self):
        _, ops = fixture()
        for bad in (ops[6:], ops + ops[:6], ops[:7] + ops[8:], ops[:4] + ops[5:], reuse.grouped(ops)):
            with self.assertRaises(ValueError):
                reuse.grouped(bad)
        for i, j in ((0, 1), (1, 1), (1, 3), (1, 4), (2, 4), (2, 8), (2, 11), (2, 16),
                     (3, 0), (3, 2), (4, 0), (4, 5), (4, 6), (4, 8), (4, 10), (5, 1),
                     (8, 1), (11, 2)):
            with self.subTest(command=i, param=j), self.assertRaises(ValueError):
                bad = deepcopy(ops)
                bad[i][4][j] += 1
                reuse.grouped(bad)
        for i in (1, 2, 4):
            bad = ops.copy()
            bad[i] = (*ops[i][:3], 2, *ops[i][4:])
            with self.assertRaises(ValueError):
                reuse.grouped(bad)
        bad = reuse.grouped(ops)
        bad[2][4][1] = 1
        with self.assertRaises(ValueError):
            reuse.labels(bad)

    def test_reject_invalid_tier_maps(self):
        for fault in ("duplicate", "overlap", "truncated"):
            graph, ops = fixture()
            if fault == "duplicate":
                graph.arena[2] = 1
            elif fault == "overlap":
                graph.arena[258], graph.arena[259] = 0, -1
            else:
                del graph.arena[513:]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                reuse.tiers(graph, ops)


def mixed():
    # Experts 0, 1 and 2 have fanouts 4, 3 and 2 in different rank positions.
    ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 1, 0, 9, 10, 11, 12,
           13, 14, 0, 15, 16, 17, 1, 18, 19, 20, 21, 22, 23, 24, 25, 0]
    members = list(range(1, 33))
    members[:3] = [0x20130c01, 0x00170b02, 0x00000a03]
    for slot in (9, 10, 11, 18, 22, 31):
        members[slot] = 0
    return [(ids + members)*40 for _ in range(16)], [[67, 64]*128 for _ in range(40)]


class ReplayTests(unittest.TestCase):
    def test_group_counts_and_packed_weight_bytes(self):
        blocks, tiers = mixed()
        report = reuse.summarize(blocks, tiers)
        self.assertEqual(json.loads(json.dumps(report)), report)
        layers = 16 * 40
        self.assertEqual(report["assignments"], layers*32)
        self.assertEqual(report["unique"], layers*26)
        self.assertEqual(report["collapsed_slots"], layers*6)
        self.assertEqual(report["fanout"], {"1": layers*23, "2": layers, "3": layers, "4": layers})
        gu = layers * (17*540672 + 15*819200)
        grouped = layers * 13 * (540672 + 819200)
        down, reused = layers*32*409600, layers*26*409600
        for name, before, after in (("down", down, reused), ("gate_up", gu, grouped),
                                    ("total", gu+down, grouped+reused)):
            self.assertEqual(report["logical_packed_bytes"][name],
                             dict(without_reuse=before, with_reuse=after, saved=before-after))

    def test_layer_tiers_and_nonoverlap(self):
        blocks, tiers = mixed()
        first = reuse.summarize(blocks, tiers)
        tiers[39] = [64, 67]*128
        changed = reuse.summarize(blocks, tiers)
        delta = (changed["logical_packed_bytes"]["total"]["saved"] -
                 first["logical_packed_bytes"]["total"]["saved"])
        self.assertEqual(delta, 16*2*(819200-540672))
        distinct = list(range(224, 256)) + list(range(1, 33))
        report = reuse.summarize([distinct*40]*16, tiers)
        self.assertEqual(report["unique"], 20480)
        self.assertEqual(report["logical_packed_bytes"]["total"]["saved"], 0)

    def test_bad_shape_ids_tiers_and_noncanonical_descriptors(self):
        blocks, tiers = mixed()
        for b, t in ((blocks[:-1], tiers), (blocks + [[]], tiers), ([[]]*16, tiers),
                     (blocks, tiers[:-1]), (blocks, [[67]*255]*40)):
            with self.assertRaises(ValueError):
                reuse.summarize(b, t)
        for i, value in ((0, True), (0, -1), (0, 256), (1, 0), (32, 0x200c1301),
                         (33, 0x01170b02), (34, 3), (35, 4.), (43, 12), (63, 2**32)):
            with self.subTest(slot=i, value=value), self.assertRaises(ValueError):
                invalid, _ = mixed()
                invalid[-1][-64+i] = value
                reuse.summarize(invalid, tiers)
        for value in (True, 64., 66):
            tiers[-1][-1] = value
            with self.assertRaises(ValueError):
                reuse.summarize(blocks, tiers)
