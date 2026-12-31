"""Compare batched execution and recovery after rejected drafts to serial steps."""
from array import array
import ctypes as ct
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import test_native_verify as fixture
from benchmarks.native_runtime import intel_graph as g
from benchmarks.native_runtime.intel_route import optimize
from benchmarks.native_runtime.intel_schedule import compact_kv

ARENA = 65536


class QuadGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name)
        core = path / "core.gguf"
        # Exercise the production six-slot history on a small fixture.
        writer = fixture.write_gguf

        def four_taps(filename, metadata, tensors):
            if filename == core:
                key = fixture.text("qwen4exp.ssm.conv_kernel")
                metadata = [key + struct.pack("<II", 4, 4) if item.startswith(key) else item
                            for item in metadata]
                for i, (name, shape, kind, data) in enumerate(tensors):
                    if name == "blk.0.ssm_conv1d.weight":
                        tensors[i] = (name, (4, 64), kind, data + data[:64*4])
            writer(filename, metadata, tensors)

        with patch.object(fixture, "write_gguf", four_taps):
            fixture.checkpoint(core, path / "table.gguf")
        with patch.object(g, "ARENA_FLOATS", ARENA):
            cls.graph = g.build(core)

    def test_spans_and_frames(self):
        graph = self.graph
        self.assertEqual(g.BATCHES, (1, 2, 3, 4))
        self.assertEqual(graph.lookup - graph.hidden, 4 * 256)
        self.assertEqual(graph.winners - graph.lookup, 4 * 128)
        for batch, ops in zip(g.BATCHES, graph.programs, strict=True):
            self.assertEqual(optimize(graph, batch)[0], ops)
            args = {op: p for op, _, _, _, p, _ in ops}
            self.assertEqual(args[g.ARGMAX][2], graph.winners + 4 * 2 * g.TILES)
            self.assertEqual(args[g.CONVOLVE][9], batch)
            self.assertEqual(args[g.DELTA][11], batch)
            self.assertEqual(graph.state_spans, (
                (args[g.PLE_GATE][6], 65 * 256),
                (args[g.CONVOLVE][3], 6 * 64),
                (args[g.DELTA][6], 4 * 32 * 8),
                (args[g.ROTATE][6], 65 * 64),
                (args[g.ROTATE][7], 65 * 64),
            ))
        end = graph.winners + 8 * g.TILES
        for offset, count in graph.state_spans:
            self.assertGreaterEqual(offset, end)
            end = offset + count
            self.assertLessEqual(end, len(graph.arena))
            self.assertFalse(any(graph.arena[offset:end]))

    def test_pack_all_positions(self):
        size = g.CAPACITY * 2 * 256
        for batch in g.BATCHES:
            with self.subTest(batch=batch):
                ops = []
                for layer in range(10):
                    k = 4096 + 2 * size * layer
                    v = k + size
                    ops.append((g.ROTATE, 18, batch, 1, [1, 2, 3, 4, 5, 6, k, v, 256, 16, 2, 64, 7, 8], None))
                    ops.append((g.ATTENTION, 16, batch, 1, [6, 1, k, v, 9, 256, 16, 2], None))
                compact = compact_kv(ops, batch=batch)
                for old, new in zip(ops, compact, strict=True):
                    self.assertEqual(old[:4], new[:4])
                    i = 7 if old[0] == g.ROTATE else 3
                    p = old[4]
                    self.assertEqual(new[4], [*p[:i], p[i] - size // 2, *p[i+1:], 1])
                other = batch % 4 + 1
                for bad in (True, 0, other, float(batch), 8):
                    with self.assertRaises(ValueError):
                        compact_kv(ops, batch=bad)
                ops[-1] = (g.ATTENTION, 16, other, 1, *ops[-1][4:])
                with self.assertRaises(ValueError):
                    compact_kv(ops, batch=batch)

    def test_serial_state_and_outputs(self):
        root = Path(__file__).resolve().parents[1] / "runtime/intel"
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)
        # Reuse the KV test's cooperative CPU lanes for all stateful kernels.
        source = (root / "ops.cl").read_text().replace("local float s[", "static float s[")
        (path / "ops_host.inc").write_text(source)
        lib = path / "quad.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-fno-strict-aliasing",
                        "-Wall", "-Wextra", "-Werror", "-Wno-attributes",
                        "-I", str(path), str(root / "tests/kv_host.c"), "-lm", "-o", str(lib)], check=True, timeout=30)
        run = ct.CDLL(str(lib)).execute
        run.argtypes = [ct.c_uint32] * 3 + [ct.c_void_p] * 2
        run.restype = None
        # Each entry is (submitted, committed). Repeated partial acceptance
        # wraps both rings and includes all four starting recurrent slots.
        partial = [(4, 1), (4, 2), (4, 3), (4, 4), (4, 1), (1, 1), (1, 1), (1, 1)]
        mixed = [(3, 1), (3, 2), (3, 3), (2, 1), (3, 1), (4, 2), (3, 2), (2, 2)]
        for pos, packed, schedule in ((1, False, [(4, 4)]), (61, True, [(4, 4)]), (51, True, partial),
                                      (1, True, [(3, 3)] * 21 + [(1, 1)]), (51, True, mixed)):
            with self.subTest(pos=pos, packed=packed, schedule=schedule):
                n = sum(committed for _, committed in schedule)
                serial = self.replay(run, [(1, 1)] * n, pos, packed)
                batched = self.replay(run, schedule, pos, packed)
                for key in serial:
                    self.assertTrue(serial[key] == batched[key], f"Mismatch at {key}")

    def replay(self, run, schedule, pos, packed):
        # Keep only committed rows identical. Corrupt all rejected inputs so
        # accidentally consuming a stale future row will change later outputs.
        rng = Random(940)
        graph = self.graph
        a = graph.arena[:] + array("f", [0]) * (ARENA - len(graph.arena))

        def values(n):
            return array("f", (rng.uniform(-1., 1.) for _ in range(n)))

        for start, size in graph.state_spans:
            a[start:start+size] = values(size)
        if packed:
            key, kv_size = graph.state_spans[-2]
            a[key:key+kv_size] = array("f", struct.pack(f"<{2*kv_size}e", *values(2*kv_size)))
        initial = a[:len(graph.arena)].tobytes()
        n = sum(committed for _, committed in schedule)
        hidden = values(n * 256)
        data = {name: values(n * p[3]) for op, _, _, _, p, name in graph.programs[0]
                if op == g.MAT and not p[7]}
        outputs = {g.CONVOLVE: (4, 64), g.DELTA: (7, 32), g.GATE: (4, 32), g.ROTATE: (5, 128),
                   g.ATTENTION: (4, 128), g.PLE_GATE: (5, 256), g.PLE_ADD: (0, 256)}
        result = {op: bytearray() for op in outputs}
        step = 0
        for batch, committed in schedule:
            ops = graph.programs[g.BATCHES.index(batch)]
            a[0], a[1] = pos + step, (pos + step) % 4

            def supply(start, width, source):
                a[start:start+committed*width] = source[step*width:(step+committed)*width]
                a[start+committed*width:start+batch*width] = values((batch-committed)*width)

            supply(graph.hidden, 256, hidden)
            for op, x, y, _, params, name in ops:
                if op == g.MAT and name in data:
                    supply(params[1], params[3], data[name])
                if op not in outputs:
                    continue
                p = params.copy()
                if packed and op in (g.ROTATE, g.ATTENTION):
                    p[7 if op == g.ROTATE else 3] -= kv_size // 2
                    p.append(1)
                run(op, x, y, a.buffer_info()[0], (ct.c_uint32 * 32)(*p))
                i, width = outputs[op]
                rows = a[p[i]:p[i]+committed*width]
                self.assertTrue(all(map(math.isfinite, rows)))
                result[op].extend(rows.tobytes())
            step += committed
        # Every rejected position has now been replaced with its true row.
        for start, size in graph.state_spans:
            result["state", start] = a[start:start+size].tobytes()
        # The inactive half of the KV allocation remains untouched.
        if packed:
            start, size = graph.state_spans[-1]
            self.assertTrue(result["state", start] == initial[4*start:4*(start+size)])
        return result
