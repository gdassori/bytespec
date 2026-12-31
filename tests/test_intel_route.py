"""Offline tests of the Level Zero routed gate/up command rewrite."""
from array import array
from copy import deepcopy
from types import SimpleNamespace
import unittest

from benchmarks.native_runtime import intel_graph as ig
from benchmarks.native_runtime.intel_route import optimize


def fixture(rotated=True, batches=ig.BATCHES):
    """One split FFN with interleaved experts, distinct maps and recycled scratch."""
    arena = array("f", [0, 0])
    signs = len(arena)
    arena.extend([1, -1] * 1024)
    lo = [i - i // 4 if i % 4 < 3 else -1 for i in range(256)]
    hi = [63 - i // 4 if i % 4 == 3 else -1 for i in range(256)]
    tensors, maps = {}, []
    for part in ("gate", "up"):
        for tier, depth, kind, stride, mapping in (("", 192, 67, 432, lo), ("_hi", 64, 64, 640, hi)):
            name = f"blk.7.ffn_{part}_exps{tier}.weight"
            tensors[name] = SimpleNamespace(kind=kind, shape=(2048, 512, depth),
                                            n_bytes=stride * 512 * depth)
            maps.append(len(arena))
            arena.extend(mapping)

    def program(batch):
        slots = batch * 8
        x = ig.ARENA_FLOATS - 2048 * batch
        logits = x - 256 * batch
        selection, mass = logits - slots, logits - slots * 2
        output, gate, up = (mass - i * slots * 512 for i in (1, 2, 3))
        ops = [(ig.ROUTE, 1, batch, 1, [logits, selection, mass, 256, 8, 1065353216], None)]
        for i, name in enumerate(tensors):
            dest = gate if i < 2 else up
            src = x
            if rotated:
                src = dest - 2048 * batch
                ops.append((ig.HADAMARD, 4, batch, 1, [x, src, 2048, 512, signs, 0, 0], None))
            args = [src, dest, 2048, 512, batch, tensors[name].kind,
                    640 if i % 2 else 432, 8, selection, maps[i], 0]
            ops.append((ig.MAT, 512, 1, slots, args, name))
        ops.append((ig.SWIGLU, 4, slots, 1, [gate, up, output, 512, 512], None))
        ops.append((ig.MAT, 2048, 1, slots, [output, up - slots * 2048, 512, 2048, batch,
                                           64, 160, 8, selection, 0, 1], "blk.7.ffn_down_exps.weight"))
        return ops

    return SimpleNamespace(arena=arena, width=2048, tensors=tensors, programs=[program(b) for b in batches])


class RouteTests(unittest.TestCase):
    def test_abi_last_scratch_and_control(self):
        graph = fixture()
        original = deepcopy(graph)
        for batch, ops in enumerate(graph.programs, 1):
            result, stats = optimize(graph, batch)
            self.assertEqual(stats, dict(fused_layers=1, skipped_groups=8192 * batch,
                                         removed_hadamards=3, removed_dispatches=6))
            # Keeping the first projection's transform would alias up.
            gate, up = ops[-2][4][:2]
            self.assertLessEqual(up, ops[1][4][1])
            self.assertLess(ops[1][4][1], gate)
            self.assertEqual(result[:2], [ops[0], ops[7]])
            self.assertEqual(result[3:], ops[-2:])
            self.assertEqual(result[2], (89, 512, 1, 8 * batch, [
                ops[7][4][1], gate, 2048, 512, batch, 67, 432, 8, ops[0][4][1], ops[2][4][9], 0,
                192, 256, ops[4][4][9], 640, 64, up], tuple(graph.tensors)))
            self.assertEqual(graph, original)

    def test_identity_transform(self):
        graph = fixture(rotated=False)
        result, stats = optimize(graph, 2)
        self.assertEqual(stats, dict(fused_layers=1, skipped_groups=16384,
                                     removed_hadamards=0, removed_dispatches=3))
        self.assertEqual(result[1][0], 89)
        self.assertEqual(result[1][4][0], graph.programs[1][1][4][0])
        graph.programs[1][3][4][0] += 1
        self.assert_control(graph, batch=2)

    def assert_control(self, graph, batch=1):
        before = deepcopy(graph.programs[batch - 1])
        result, stats = optimize(graph, batch)
        self.assertEqual(result, before)
        self.assertEqual(stats, dict(fused_layers=0, skipped_groups=0,
                                     removed_hadamards=0, removed_dispatches=0))

    def test_mapping_content_and_bijection(self):
        for changed in ((6,), (8,), (2, 6), (4, 8)):
            with self.subTest(changed=changed):
                graph = fixture()
                for index in changed:
                    offset = graph.programs[0][index][4][9]
                    if index in (2, 6):
                        graph.arena[offset] = 1  # Duplicate plane.
                    else:
                        graph.arena[offset] = 2  # Same expert owned by both tiers.
                self.assert_control(graph)
        graph = fixture()
        up_low = graph.programs[0][6][4][9]
        # Individually valid bijections that disagree must stay separate.
        graph.arena[up_low:up_low + 2] = array("f", [1, 0])
        self.assert_control(graph)

    def test_signs_and_transform_shape(self):
        graph = fixture()
        other = len(graph.arena)
        graph.arena.extend(graph.arena[2:2050])
        graph.programs[0][5][4][4] = other
        self.assertEqual(optimize(graph, 1)[1]["fused_layers"], 1)
        graph.arena[other + 2047] *= -1
        self.assert_control(graph)
        for op, arg in ((1, 0), (3, 1), (5, 3), (7, 4), (7, 5)):
            with self.subTest(op=op, arg=arg):
                graph = fixture()
                graph.programs[0][op][4][arg] += 1
                self.assert_control(graph)

    def test_scratch_alias_and_invalid_geometry(self):
        for index in ig.BATCHES:
            with self.subTest(batch=index):
                graph = fixture()
                ops = graph.programs[index - 1]
                up = ops[-2][4][1]
                # Even a one-element overlap at the far end of the last
                # batch would cause a cross-workgroup read/write race.
                ops[7][4][1] = ops[8][4][0] = up - index * 2048 + 1
                self.assert_control(graph, index)
        for op, arg in ((0, 3), (2, 5), (4, 6), (6, 8), (8, 10), (9, 1)):
            with self.subTest(op=op, arg=arg):
                graph = fixture()
                graph.programs[0][op][4][arg] += 1
                self.assert_control(graph)
        graph = fixture()
        graph.tensors["blk.7.ffn_up_exps_hi.weight"].n_bytes -= 1
        self.assert_control(graph)

    def test_skip_only_incompatible_layer(self):
        graph = fixture()
        ops = graph.programs[0]
        mixed = ops[:3] + ops[4:]
        graph.programs[0] = mixed + ops + ops[:8]
        result, stats = optimize(graph, 1)
        self.assertEqual(result[:len(mixed)], mixed)
        self.assertEqual(result[-8:], ops[:8])
        self.assertEqual(stats["fused_layers"], 1)
        self.assertEqual(stats["removed_dispatches"], 6)
        for bad in (False, 0, 3., 5):
            with self.assertRaises(ValueError):
                optimize(graph, bad)
