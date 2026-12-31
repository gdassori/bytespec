"""Offline schedule tests for the crossed projection experiment."""
from collections import Counter
from copy import deepcopy
from itertools import permutations
import unittest

from benchmarks.native_runtime import intel_factor as factor, intel_graph as g
from benchmarks.native_runtime.intel_route import FUSED_GU
from benchmarks.native_runtime.intel_schedule import compact_kv, specialize


def matrix(stem, width, rows):
    args = [50000, 60000, width, rows, 1, 66, width // 128 * 80, 0, 0, 0, 0]
    return g.MAT, rows, 1, 1, args, stem + ".weight"


def schedule():
    ops = []
    for layer in range(40):
        prefix = f"blk.{layer}."
        for mixer in ("attn", "ffn"):
            ops.append(matrix(prefix + f"hc_{mixer}_down_inject", 8192, 260))
            ops.append(matrix(prefix + f"hc_{mixer}_up", 256, 8192))
        for part in ("gate", "up"):
            ops.append(matrix(prefix + f"ffn_{part}_shexp", 2048, 512))
        ops.append(matrix(prefix + "ffn_down_shexp", 512, 2048))
        ops.append(matrix(prefix + "ffn_gate_inp_shexp", 2048, 1))
        if layer % 4 == 3:
            base = layer * 100000
            cache = [base, base + g.CAPACITY * 512]
            ops.append((g.ROTATE, 18, 1, 1, [0]*6 + cache + [256, 16, 2, 64, 1, 1], None))
            ops.append((g.ATTENTION, 16, 1, 1, [0, 0, *cache, 0, 256, 16, 2], None))
    ops.append(matrix("output_hc_up", 256, 8192))
    return compact_kv(specialize(ops)[0])


class FactorTests(unittest.TestCase):
    def test_position_and_carryover_balance(self):
        arms = ("current", "shared", "mixer", "both")
        self.assertEqual(len(factor.ORDER), 16)
        rows = [factor.ORDER[i:i + 4] for i in range(0, 16, 4)]
        for group in [*rows, *zip(*rows)]:
            self.assertCountEqual(group, arms)
        transitions = [pair for row in rows for pair in zip(row, row[1:])]
        self.assertCountEqual(transitions, permutations(arms, 2))

    def test_arms_restore_only_the_expected_products(self):
        ops = schedule()
        original = deepcopy(ops)
        stages = factor.labels(ops)
        self.assertEqual(Counter(stages)["channel_mixer_up"], 81)
        self.assertEqual(Counter(stages)["channel_mixer_down"], 80)
        for arm, count in (("current", 0), ("shared", 120), ("mixer", 81), ("both", 201)):
            variant, changes = factor.variant(ops, arm)
            self.assertEqual(changes, count)
            self.assertEqual(factor.labels(variant), stages)
            for before, after, label in zip(ops, variant, stages[1:-1], strict=True):
                shared = label in ("shared_gate", "shared_up", "shared_down")
                mixer = label == "channel_mixer_up"
                if (shared and arm in ("shared", "both")) or (mixer and arm in ("mixer", "both")):
                    self.assertEqual(after, (g.MAT, *before[1:4], before[4][:11], before[5]))
                else:
                    self.assertEqual(before, after)
            variant[0][4][0] += 1
            self.assertEqual(ops, original)

    def test_reject_wrong_abi_and_incomplete_coverage(self):
        ops = schedule()
        with self.assertRaises(ValueError):
            factor.variant(ops, "unknown")
        for bad in (ops[:-1], ops + [ops[1]], ops[:4] + ops[5:]):
            with self.assertRaises(ValueError):
                factor.variant(bad, "current")
        for index in (0, 2, 3, 4, 5, 6, 7, 10, 13):
            bad = deepcopy(ops)
            bad[1][4][index] = bad[1][4][1] if index == 0 else bad[1][4][index] + 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                factor.variant(bad, "both")
        op = ops[4]
        for invalid in ((g.MAT, *op[1:]), (op[0], 42, *op[2:]),
                        (*op[:4], op[4][:-1], op[5]), (*op[:5], "blk.40.ffn_gate_shexp.weight")):
            bad = ops.copy()
            bad[4] = invalid
            with self.assertRaises(ValueError):
                factor.variant(bad, "shared")

    def test_dispatch_labels_include_untouched_kernels(self):
        ops = [matrix(name, 2048, 512) for name in (
            "blk.1.attn_qkv_gate", "blk.1.ssm_beta_alpha", "blk.1.ssm_out", "blk.1.ffn_gate_inp")]
        ops.extend((op, 1, 1, 1, [], None) for op in (g.ROUTE, g.HADAMARD, FUSED_GU))
        ops.extend((g.SWIGLU, 1, y, 1, [], None) for y in (8, 1))
        ops.extend([matrix("output_hi", 2048, 40960), matrix("output_lo", 2048, 207360),
                    (g.ARGMAX, 256, 1, 1, [], None)])
        self.assertEqual(factor.labels(ops), [
            "embed", "ssm_qkv", "ssm_beta", "ssm_out", "router_mat", "selection", "hadamard",
            "expert_gate_up", "expert_swiglu", "shared_swiglu", "vocabulary_hi", "vocabulary_lo",
            "vocabulary_argmax", "winner"])
        with self.assertRaises(ValueError):
            factor.labels([matrix("unknown", 2048, 512)])
