import unittest

from benchmarks import maple_weights as weights
from benchmarks.maple_session import MODEL_BYTES


def routes():
    return {layer: [list(range(8)), list(range(8, 16))] for layer in range(24)}


def budget(selection, variant="TQ1_0", head=True, attention=True, extra=0):
    return weights.pair_budget(variant, selection, reuse_head=head,
                               reuse_attention=attention, extra_pair_bytes=extra)


class MapleWeightsTests(unittest.TestCase):
    def test_pinned_file_delta_covers_all_experts_and_attention(self):
        # Only the *difference* cancels the common tensors and file metadata.
        diff = (24 * 256 * weights.EXPERT_BLOCKS + weights.ATTENTION_BLOCKS) * (
            weights.BLOCK_BYTES["TQ2_0"] - weights.BLOCK_BYTES["TQ1_0"]
        )
        self.assertEqual(diff, MODEL_BYTES["TQ2_0"] - MODEL_BYTES["TQ1_0"])

    def test_output_head_against_independent_f16_file_deltas(self):
        # Official F16-head LFS sizes linked in docs/maple.md. No download.
        f16_files = {"TQ1_0": 5_431_316_000, "TQ2_0": 6_349_082_144}
        for variant, file_bytes in f16_files.items():
            delta = file_bytes - MODEL_BYTES[variant]
            self.assertEqual(delta, 2 * weights.HIDDEN * weights.VOCAB - weights.HEAD_BYTES)

    def test_zero_overlap_dense_reuse_and_rejected_work(self):
        for variant, active, attention in (("TQ1_0", 121.5, 50.625), ("TQ2_0", 148.5, 61.875)):
            result = budget(routes(), variant)
            single = (166.921875 + active + attention) * 2**20
            self.assertEqual(result["single_bytes"], single)
            self.assertEqual(result["pair_bytes"], single + active * 2**20)
            self.assertEqual(result["acceptance_break_even"], active * 2**20 / single)
            self.assertEqual(budget(routes(), variant, False, False)["acceptance_break_even"], 1)
            self.assertGreater(budget(routes(), variant, False, False, 1)["acceptance_break_even"], 1)

    def test_overlap_is_layer_local_and_independent_of_rank(self):
        selection = routes()
        for layer in range(12):
            selection[layer][1] = list(reversed(selection[layer][0]))
        result = budget(selection)
        self.assertEqual(result["shared_assignments"], 96)
        self.assertEqual(result["pair_expert_union_bytes"], 1.5 * result["single_expert_bytes"])
        for layer in range(12, 24):
            selection[layer][1] = selection[layer][0]
        result = budget(selection)
        self.assertEqual(result["acceptance_break_even"], 0)
        for head, attention, key in ((False, True, "single_head_bytes"),
                                     (True, False, "single_attention_bytes")):
            changed = budget(selection, head=head, attention=attention)
            self.assertEqual(changed["pair_bytes"] - result["single_bytes"], result[key])

    def test_reject_invalid_routes_and_assumptions(self):
        for bad in ([list(range(8))], [list(range(8)), [1] * 8],
                    [list(range(8)), list(range(7))], [list(range(8)), list(range(249, 257))]):
            with self.assertRaises(ValueError):
                budget({**routes(), 23: bad})
        for args in ({"selection": {}}, {"variant": "Q4_K"}, {"head": 1},
                     {"attention": None}, {"extra": True}, {"extra": -1}, {"extra": 0.5}):
            with self.assertRaises(ValueError):
                budget(**{"selection": routes(), **args})

    def test_scenario_grid(self):
        rows = list(weights.scenarios())
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({(r["variant"], r["reuse_head"], r["reuse_attention"],
                               r["shared_assignments"]) for r in rows}), len(rows))
