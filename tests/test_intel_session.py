"""Offline tests for the Intel projection supervisor and evidence checks."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_session as session


def record():
    return dict(vendor=32902, device=32081, frequency_hz=20_000_000, timestamp_bits=36,
                samples=[dict(arm=arm, ticks=1000 if arm == "control" else 500,
                              wall_ns=60_000 if arm == "control" else 35_000)
                         for arm in ["control", "visa", "visa", "control"] * 5])


class TimingTests(unittest.TestCase):
    def test_timestamp_checks_and_order(self):
        for key, bad in (("vendor", 99), ("device", 1), ("frequency_hz", 0), ("frequency_hz", True),
                         ("frequency_hz", 1e9), ("timestamp_bits", 0), ("timestamp_bits", 65),
                         ("samples", record()["samples"][:-1]), ("extra", 1)):
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                session.timings({**record(), key: bad})
        for key, bad in (("arm", "visa"), ("ticks", 0), ("ticks", True), ("ticks", 1 << 36),
                         ("ticks", 2000), ("wall_ns", 2), ("wall_ns", -1), ("wall_ns", 60_000.0)):
            evidence = record()
            evidence["samples"][8][key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                session.timings(evidence)
        ambiguous = dict(record(), timestamp_bits=16)
        ambiguous["samples"][0]["wall_ns"] = 4_000_000
        with self.assertRaisesRegex(ValueError, "duration"):
            session.timings(ambiguous)


class SessionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        root = Path(enter(tempfile.TemporaryDirectory()))
        self.folder = root / "output"
        self.folder.mkdir()
        self.core, self.binary = root / "core", root / "binary"
        self.core.write_bytes(b"core")
        self.binary.write_bytes(b"binary")
        self.digest = sha256(b"binary").hexdigest()
        enter(patch.dict(os.environ, GITHUB_SHA="a"*40, GITHUB_RUN_ID="123",
                         GITHUB_RUN_ATTEMPT="1", EXPECTED_BINARY=self.digest))
        enter(patch.object(session.weights, "ROWS", 128))
        self.parts = [bytearray([i]) * n for i, n in enumerate((128*16*64, 128*16*16, 128*16*4, 8192))]
        self.references = {i: i / 8 for i in range(128)}
        self.values = struct.pack("<128f", *self.references.values())
        self.output = self.values * 2
        self.power = enter(patch.object(session.hw, "conditions", return_value={"ac_online": True}))
        self.access = enter(patch.object(session.hw, "device_access", return_value={
            "gpu_render_nodes": {"renderD128": "read_write"}}))
        self.prepare = enter(patch.object(session, "prepare", return_value=(
            self.core, session.identity(self.core))))
        self.load = enter(patch.object(session.weights, "load",
                                       return_value=(*self.parts, self.references)))
        self.guard = enter(patch.object(session, "guarded", side_effect=self.launch))

    def launch(self, report, command, folder, name):
        exe, image, result = map(Path, command)
        self.assertEqual((exe, folder, name), (self.binary, self.folder, "intel-u27"))
        self.assertEqual(image.parent.parent, self.folder)
        self.assertEqual(image.parent, result.parent)
        self.assertEqual(image.read_bytes(), b"".join(self.parts))
        result.write_bytes(self.output)
        return record()

    def receipt(self, status):
        self.assertEqual(session.run(self.folder, self.binary), int(status != "ok"))
        data = json.loads((self.folder / "intel-u27.json").read_bytes())
        self.assertEqual(data["status"], status)
        session.hw.require_telemetry_policy(data)
        self.assertFalse(any(p.is_dir() for p in self.folder.iterdir()))
        if status != "ok":
            self.assertNotIn("summary", data)
        return data

    def test_receipt_and_exclusive_output(self):
        data = self.receipt("ok")
        self.assertTrue(self.prepare.call_args.kwargs["paced_hash"])
        self.assertEqual(data["binary_sha256"], self.digest)
        self.assertEqual(data["input"]["sha256"], sha256(b"".join(self.parts)).hexdigest())
        self.assertTrue(data["parity"]["bit_exact"])
        self.assertEqual(data["parity"]["cpu_reference_rows"], 128)
        self.assertEqual(data["parity"]["cpu_max_abs_error"], 0)
        self.assertEqual(data["parity"]["visa_sha256"], sha256(self.values).hexdigest())
        self.assertEqual(len(data["samples"]), 20)
        self.assertEqual(data["samples"][0]["gpu_ns"], 50_000)
        self.assertEqual(data["summary"]["gpu_ns"]["speedup"], 2)
        self.assertEqual(data["summary"]["wall_ns"]["median"]["visa"], 35_000)
        with self.assertRaises(FileExistsError):
            session.run(self.folder, self.binary)
        self.guard.assert_called_once()

    def test_output_checks(self):
        file = self.folder / "test.bin"
        for raw in (self.output[:-1], self.output + b"x", bytes(len(self.values)) + self.values,
                    (self.values[:-4] + struct.pack("<f", float("nan"))) * 2,
                    (struct.pack("<f", -0.0) + self.values[4:]) + self.values):
            file.write_bytes(raw)
            with self.assertRaises(ValueError):
                session.compare(file, self.references)
        file.write_bytes(self.output)
        for refs in ({}, dict(self.references, extra=0), {**self.references, 0: float("nan")},
                     {**self.references, 0: 0.001}):
            with self.assertRaises(ValueError):
                session.compare(file, refs)
        self.assertGreater(session.compare(file, {**self.references, 127: 15.8751})["cpu_max_abs_error"], 0)

    def test_no_result_on_parity_failure(self):
        self.output = bytes(len(self.output))
        self.assertEqual(self.receipt("failed")["phase"], "verify")

    def test_input_changed(self):
        def changed(*args):
            data = self.launch(*args)
            self.core.write_bytes(b"replaced")
            return data
        self.guard.side_effect = changed
        self.assertIn("changed", self.receipt("failed")["error"])

    def test_bad_binary(self):
        self.binary.write_bytes(b"changed")
        self.receipt("failed")
        self.prepare.assert_not_called()

    def test_unavailable_gpu(self):
        self.access.return_value["gpu_render_nodes"].clear()
        self.receipt("deferred")
        self.guard.assert_not_called()

    def test_power_loss(self):
        self.power.return_value["ac_online"] = False
        self.receipt("deferred")
        self.load.assert_not_called()
