"""Offline checks of the Intel recorder and sparse GPU input frames."""
from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import test_native_verify as fixture
from runtime.tests.vulkan_stream import tiered
from benchmarks.native_runtime import intel_graph as graph
from benchmarks.native_runtime.intel_gather import Gather, MASK64


def trace(programs):
    """Serialize dispatches in recording order with first-use matrix IDs."""
    digest = sha256()
    ids = {}
    # Keep the reference recorder's program IDs for the original three widths.
    for index, batch in ((2, 4), (1, 2), (0, 1)):
        for op, x, y, z, params, name in programs[graph.BATCHES.index(batch)]:
            weight = ids.setdefault(name, len(ids) + 1) if name else 0
            line = " ".join(map(str, (index, op, x, y, z, weight, *params)))
            digest.update((line + "\n").encode("ascii"))
    return digest.hexdigest()


class GraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.core = Path(tmp.name) / "core.gguf"
        self.table = Path(tmp.name) / "table.gguf"
        fixture.checkpoint(self.core, self.table)

    def test_command_and_constant_parity(self):
        # Captured independently from the reference C++ recorder with a
        # 66 Mi-float arena, four I/O frames, four recurrent slots,
        # taps+2 history and recordings for 4, 2, 1.
        # The fixtures differ in recurrent fusions,
        # independent expert tiers and signed PRISM value-head groups.
        for writer, count, dispatches, constants in (
            (fixture.write_gguf, 72,
             "bbcdd233f19ab47630a0e39210c196805f08ad2ea8502d595974e93a3412b129",
             "0061cb7a893bfd315e5614f0259cff148960cda3a777205056c841df33dbafd0"),
            (tiered, 94,
             "551c6873d72d54898d6ee673cbb86ce260ca5f6ec96305c9116c5a3e3f16c5ad",
             "ef5ca7cea39cd4dc226df38be4682a41729c8424bdb82095ac44279196a34d4a"),
        ):
            with self.subTest(writer=writer.__name__), patch.object(fixture, "write_gguf", writer):
                fixture.checkpoint(self.core, self.table)
                plan = graph.build(self.core)
                self.assertEqual((plan.hidden, plan.lookup, plan.winners), (2, 1026, 1538))
                self.assertEqual(trace(plan.programs), dispatches)
                self.assertEqual(sha256(plan.arena).hexdigest(), constants)
                for batch, program in zip(graph.BATCHES, plan.programs, strict=True):
                    self.assertEqual(len(program), count)
                    self.assertEqual(program[-1][:4], (graph.ARGMAX, 256, batch, 1))
                    self.assertEqual([cmd[-1] for cmd in program[-3:-1]], ["output_hi.weight", "output_lo.weight"])
                    for op, x, y, z, args, name in program:
                        if op == graph.MAT:
                            self.assertEqual((x, y, z), (args[3], 1, max(1, args[7] * batch)))
                            self.assertEqual(args[4], batch)
                            self.assertEqual(args[5], plan.tensors[name].kind)
                            self.assertFalse(name.startswith("blk.2."))

                # The reference has no three-position recording. With fixed
                # state and linear scratch, its dispatch geometry and offsets
                # must be midway between the two- and four-position traces.
                for pair, triple, quad in zip(*plan.programs[1:], strict=True):
                    self.assertEqual((pair[0], pair[5]), (triple[0], triple[5]))
                    self.assertEqual((quad[0], quad[5]), (triple[0], triple[5]))
                    fields = [(*op[1:4], *op[4]) for op in (pair, triple, quad)]
                    for lo, mid, hi in zip(*fields, strict=True):
                        self.assertEqual(2 * mid, lo + hi)

    def test_invalid_state_or_permutation(self):
        with patch.object(graph, "ARENA_FLOATS", 29000), self.assertRaisesRegex(ValueError, "arena"):
            graph.build(self.core)
        plan = graph.build(self.core)
        with self.core.open("r+b") as stream:
            stream.seek(plan.data_base + plan.tensors["output_inv_perm"].offset)
            stream.write(struct.pack("<i", 1))
        with self.assertRaisesRegex(ValueError, "permutation"):
            graph.build(self.core)

    def test_invalid_expert_mapping(self):
        with patch.object(fixture, "write_gguf", tiered):
            fixture.checkpoint(self.core, self.table)
        plan = graph.build(self.core)
        with self.core.open("r+b") as stream:
            stream.seek(plan.data_base + plan.tensors["blk.1.ffn_gu_map_lo.weight"].offset)
            stream.write(struct.pack("<f", 0.5))
        with self.assertRaisesRegex(ValueError, "expert map"):
            graph.build(self.core)

    def test_input_hashes_wrap_and_stop_at_eos(self):
        plan = graph.build(self.core)
        multipliers = [MASK64, MASK64 - 1, MASK64 - 2]
        plan.metadata["qwen4exp.ple.layer_multipliers"] = multipliers
        with self.core.open("rb") as core, self.table.open("rb") as table:
            rows = Gather(plan, core, table)
            self.assertEqual(rows.scale, 1.)
            for history in ([6], [1, 7, 6], [5, 3, 6], [4, 5, 3, 6]):
                previous, older = (7, 7) if len(history) < 2 or history[-2] == 7 else (3, 5)
                key = (6 * MASK64 ^ previous * (MASK64 - 1)) & MASK64
                first = key % 9
                second = 9 + ((key ^ older * (MASK64 - 2)) & MASK64) % 8
                core.seek(plan.data_base + plan.tensors["token_embd.weight"].offset + 6 * 80)
                expected = core.read(80)
                for index in (first, second):
                    table.seek(rows.ple_offset + index * 68)
                    expected += table.read(68)
                self.assertEqual(rows.rows(history), expected)
            self.assertEqual(rows.rows([6]), rows.rows([1, 7, 6]))
            for invalid in ([], [4, 8], [-1], [True], [1] * 66):
                with self.assertRaises(ValueError):
                    rows.rows(invalid)

    def test_split_identity_range_and_scale(self):
        original = fixture.write_gguf

        def with_scale(path, metadata, tensors):
            if path == self.core:
                tensors.append(("per_layer_token_embd.scale", [1], 0, struct.pack("<f", 0.25)))
            original(path, metadata, tensors)

        with patch.object(fixture, "write_gguf", with_scale):
            fixture.checkpoint(self.core, self.table)
        plan = graph.build(self.core)
        with self.core.open("rb") as core, self.table.open("rb") as table:
            self.assertEqual(Gather(plan, core, table).scale, 0.25)
            plan.metadata["qwen4exp.ple.head_vocab_sizes"] = [9, 9]
            with self.assertRaisesRegex(ValueError, "head range"):
                Gather(plan, core, table)
            with self.assertRaisesRegex(ValueError, "split identity"):
                Gather(plan, core, core)
