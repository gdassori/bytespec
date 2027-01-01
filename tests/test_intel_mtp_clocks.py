"""Synthetic B3 receipts for the offline clock diagnostic."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_mtp_clocks as clocks


def fixture(archived=False, siblings=False, selective=False, qkv=False, gu2_block=False, qkv_quad=False,
            delta=False, reads=False, combined=False):
    if combined:
        method = "causal_mtp3_delta_mixer_fp16"
        arms = ("base", "delta_mixer", "qkv_quad", "mixer_reads")
        offsets = (0, 1, 3, 2)
    elif reads:
        method = "causal_mtp3_plane_reads_fp16"
        arms = ("base", "qkv_reads", "qkv_quad", "mixer_reads")
        offsets = (0, 1, 3, 2)
    elif delta:
        method = "causal_mtp3_qkv_delta_fp16"
        arms = ("base", "qkv_planes", "qkv_quad", "qkv_delta")
        offsets = (0, 1, 3, 2)
    elif qkv_quad:
        method = "causal_mtp3_qkv_quad_fp16"
        arms = ("base", "qkv_planes", "qkv_quad", "selective4")
        offsets = (0, 1, 3, 2)
    elif gu2_block:
        method = "causal_mtp3_gu2_block_fp16"
        arms = ("base", "qkv_planes", "gu2_block", "selective4")
        offsets = (0, 1, 3, 2)
    elif qkv:
        method = "causal_mtp3_qkv_fp16"
        arms = ("base", "qkv_planes", "qkv_tile", "selective4")
        offsets = (0, 1, 3, 2)
    elif selective:
        method = "causal_mtp3_selective_fp16"
        arms = ("base", "selective", "siblings", "selective4")
        offsets = (0, 1, 3, 2)
    elif siblings:
        method = "causal_mtp3_siblings_fp16"
        arms = ("base", "planes", "siblings", "both")
        offsets = (0, 1, 3, 2)
    elif archived:
        method = "causal_mtp3_grouped_fp16"
        arms = ("base", "tile", "signed", "both")
        offsets = (0, 1, 3, 2)
    else:
        method = "causal_mtp3_verifier_fp16"
        arms = ("base", "down2", "planes", "gu2", "block", "experts2", "fused3", "both")
        offsets = (0, 1, 7, 2, 6, 3, 5, 4)
    n = len(arms)
    order = [arms[(i+j) % n] for i in range(n) for j in offsets]
    if n == 4:
        order += order[::-1]
    blocks = [dict(cursor=i, committed=3) for i in range(0, 63, 3)]
    trials = []
    start = 1000
    for i, arm in enumerate(order):
        duration = 200_000_000_000 if i == 0 else (2_000+i)*1_000_000
        trials.append(dict(arm=arm, elapsed_ns=duration, start_ns=start, tok_s=64e9/duration,
                           submissions=22, queue_ns=[70_000_000]*21+[100_000_000],
                           step_ns=[80_000_000]*21+[110_000_000], blocks=blocks, tokens=[123456]*64))
        start += duration
    rates = {arm: [t["tok_s"] for t in trials if t["arm"] == arm] for arm in arms}
    report = dict(tok_s=rates, median_tok_s={k: median(v) for k, v in rates.items()},
                  stats={k: dict(submissions=22, serial_steps=1) for k in arms},
                  times={k: [dict(verify_queue_ns=1_470_000_000) for _ in range(8)] for k in arms})
    native = dict(status="ok", phase="complete", type="bytespec_intel_decode", target_backend="level_zero",
                  worker_start_ns=1, worker_wall_ns=start, mtp4=dict(method=method, triple=report),
                  samples=[dict(monotonic_ns=999, gt_actual_mhz=900),
                           dict(monotonic_ns=1000, gt_actual_mhz=0, gt_requested_mhz=2100),
                           dict(monotonic_ns=1100, gt_actual_mhz=800, gt_requested_mhz=None),
                           dict(monotonic_ns=1200, gt_actual_mhz=None, gt_requested_mhz=2200),
                           dict(monotonic_ns=trials[1]["start_ns"], gt_actual_mhz=1500)])
    return native, dict(method=method, triple=dict(trials=trials))


class ClockTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.native = Path(directory.name)/"native-decode.json"
        self.mtp = Path(directory.name)/"mtp4.json"

    def write(self, native, data):
        self.mtp.write_bytes(json.dumps(data).encode())
        native["mtp4"]["sha256"] = sha256(self.mtp.read_bytes()).hexdigest()
        self.native.write_bytes(json.dumps(native).encode())
        return sha256(self.native.read_bytes()).hexdigest()

    def test_full_schedules_retain_low_and_unsampled_trials(self):
        for archived in (True, False):
            native, data = fixture(archived)
            digest = self.write(native, data)
            result = clocks.analyze(self.native, self.mtp, digest)
            self.assertEqual(len(result["trials"]), 32 if archived else 64)
            self.assertEqual(result["trials"][0]["tok_s"], 0.32)
            self.assertEqual(result["trials"][0]["verifier_ms_block"], 70)
            for name, arm in result["arms"].items():
                self.assertEqual(arm["trials"], 8)
                self.assertEqual(arm["median_tok_s"], native["mtp4"]["triple"]["median_tok_s"][name])
            base = result["arms"]["base"]
            self.assertEqual(base["actual_samples"], 2)
            self.assertEqual(base["below_count"], 1)
            self.assertEqual(base["unsampled_trials"], 7)
            self.assertEqual(base["low_median_trials"], 1)
            self.assertNotIn("tokens", json.dumps(result))
            self.assertNotIn("123456", json.dumps(result))

    def test_half_open_windows_missing_samples_and_strict_threshold(self):
        digest = self.write(*fixture())
        rows = clocks.analyze(self.native, self.mtp, digest)["trials"]
        self.assertEqual(rows[0]["clocks"], dict(
            samples=3, actual=dict(observed=2, missing=1, median_mhz=400, below_count=1, below_share=0.5),
            requested=dict(observed=2, missing=1, median_mhz=2150)))
        self.assertEqual(rows[1]["clocks"]["actual"]["median_mhz"], 1500)
        self.assertEqual(rows[1]["clocks"]["requested"]["missing"], 1)
        self.assertEqual(rows[2]["clocks"]["samples"], 0)
        self.assertIsNone(rows[2]["clocks"]["actual"]["below_share"])
        self.assertIsNone(rows[2]["clocks"]["requested"]["median_mhz"])
        for bad in (0, -1, True, 0.5):
            with self.assertRaises(ValueError):
                clocks.analyze(self.native, self.mtp, digest, bad)
        with patch("sys.argv", ["clocks", str(self.native), str(self.mtp), "--sha256", digest,
                                "--threshold-mhz", "801"]), patch("sys.stdout", new=StringIO()) as out:
            clocks.main()
            self.assertEqual(json.loads(out.getvalue())["trials"][0]["clocks"]["actual"]["below_share"], 1)

    def test_reject_cross_generation_schedule(self):
        for archived in (True, False):
            native, data = fixture(archived)
            native["mtp4"]["method"] = data["method"] = fixture(not archived)[1]["method"]
            digest = self.write(native, data)
            with self.assertRaises(ValueError):
                clocks.analyze(self.native, self.mtp, digest)

    def test_mirrored_siblings_schedule(self):
        digest = self.write(*fixture(siblings=True))
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual(result["arms"]["siblings"]["trials"], 8)
        self.assertEqual(len(result["trials"]), 32)

    def test_planar_reads_schedule(self):
        digest = self.write(*fixture(reads=True))
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, qkv_reads=8, qkv_quad=8, mixer_reads=8))

    def test_combined_delta_mixer_schedule(self):
        digest = self.write(*fixture(combined=True))
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, delta_mixer=8, qkv_quad=8, mixer_reads=8))

    def test_fixed_delta_schedule(self):
        digest = self.write(*fixture(delta=True))
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, qkv_planes=8, qkv_quad=8, qkv_delta=8))

    def test_qkv_quad_schedule_has_three_compact_arms(self):
        native, data = fixture(qkv_quad=True)
        digest = self.write(native, data)
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, qkv_planes=8, qkv_quad=8, selective4=8))
        native["mtp4"]["method"] = data["method"] = "causal_mtp3_gu2_block_fp16"
        digest = self.write(native, data)
        with self.assertRaisesRegex(ValueError, "arm set"):
            clocks.analyze(self.native, self.mtp, digest)

    def test_gu2_block_schedule_has_three_compact_arms(self):
        native, data = fixture(gu2_block=True)
        digest = self.write(native, data)
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, qkv_planes=8, gu2_block=8, selective4=8))
        native["mtp4"]["method"] = data["method"] = "causal_mtp3_qkv_fp16"
        digest = self.write(native, data)
        with self.assertRaisesRegex(ValueError, "arm set"):
            clocks.analyze(self.native, self.mtp, digest)

    def test_qkv_schedule_has_three_compact_arms(self):
        native, data = fixture(qkv=True)
        digest = self.write(native, data)
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, qkv_planes=8, qkv_tile=8, selective4=8))
        native["mtp4"]["method"] = data["method"] = "causal_mtp3_selective_fp16"
        digest = self.write(native, data)
        with self.assertRaisesRegex(ValueError, "arm set"):
            clocks.analyze(self.native, self.mtp, digest)

    def test_selective_schedule_requires_current_arm_order(self):
        native, data = fixture(selective=True)
        digest = self.write(native, data)
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual([r["arm"] for r in result["trials"]],
                         [t["arm"] for t in data["triple"]["trials"]])
        self.assertEqual({name: row["trials"] for name, row in result["arms"].items()},
                         dict(base=8, selective=8, siblings=8, selective4=8))
        # Relabel the entire experiment, including all summary tables.
        # Consistent measurements in a different order must still fail.
        for table in native["mtp4"]["triple"].values():
            table["selective"], table["siblings"] = table["siblings"], table["selective"]
        swap = {"selective": "siblings", "siblings": "selective"}
        for trial in data["triple"]["trials"]:
            trial["arm"] = swap.get(trial["arm"], trial["arm"])
        digest = self.write(native, data)
        with self.assertRaisesRegex(ValueError, "schedule"):
            clocks.analyze(self.native, self.mtp, digest)

    def test_paired_planes_and_siblings(self):
        native, data = fixture(siblings=True)
        native["mtp4"]["method"] = data["method"] = "causal_mtp3_stacked_fp16"
        digest = self.write(native, data)
        with self.assertRaises(ValueError):
            clocks.analyze(self.native, self.mtp, digest)
        for old, new in (("planes", "planes2"), ("both", "fused3")):
            for table in native["mtp4"]["triple"].values():
                table[new] = table.pop(old)
            for trial in data["triple"]["trials"]:
                if trial["arm"] == old:
                    trial["arm"] = new
        digest = self.write(native, data)
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual(result["arms"]["fused3"]["trials"], 8)
        native["mtp4"]["method"] = data["method"] = "causal_mtp3_fixed_fp16"
        for table in native["mtp4"]["triple"].values():
            table["fixed"] = table.pop("planes2")
        for trial in data["triple"]["trials"]:
            if trial["arm"] == "planes2":
                trial["arm"] = "fixed"
        digest = self.write(native, data)
        result = clocks.analyze(self.native, self.mtp, digest)
        self.assertEqual(result["arms"]["fixed"]["trials"], 8)

        native["mtp4"]["method"] = data["method"] = "causal_mtp3_down4_fp16"
        for table in native["mtp4"]["triple"].values():
            table["down4"] = table.pop("siblings")
        for trial in data["triple"]["trials"]:
            if trial["arm"] == "siblings":
                trial["arm"] = "down4"
        digest = self.write(native, data)
        self.assertEqual(clocks.analyze(self.native, self.mtp, digest)["arms"]["down4"]["trials"], 8)

    def test_chain_of_digests(self):
        digest = self.write(*fixture())
        with self.assertRaisesRegex(ValueError, "digest"):
            clocks.analyze(self.native, self.mtp, "0"*64)
        self.mtp.write_bytes(self.mtp.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            clocks.analyze(self.native, self.mtp, digest)

    def test_reject_inconsistent_receipts(self):
        for path, value in (
                (("status",), "deferred"), (("phase",), "decode"), (("worker_wall_ns",), 1),
                (("samples", 1, "monotonic_ns"), 999), (("samples", 1, "gt_actual_mhz"), True),
                (("samples", 1, "gt_requested_mhz"), -1), (("mtp4", "method"), "unknown"),
                (("mtp4", "triple", "tok_s", "both", 2), 1.0),
                (("mtp4", "triple", "median_tok_s", "base"), 0.32),
                (("mtp4", "triple", "times", "both", 2, "verify_queue_ns"), 1),
                (("trials", 1, "start_ns"), 1001), (("trials", 0, "tok_s"), 30),
                (("trials", 0, "arm"), "down2"), (("trials", 1, "queue_ns", 1), -1),
                (("trials", 2, "step_ns", 1), 1), (("trials", 0, "blocks", 1, "cursor"), 1),
                (("trials", 0, "blocks", 0, "committed"), 4), (("trials", 0, "submissions"), 21)):
            native, data = fixture()
            obj = data["triple"] if path[0] == "trials" else native
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            digest = self.write(native, data)
            with self.subTest(path=path), self.assertRaises(ValueError):
                clocks.analyze(self.native, self.mtp, digest)

    def test_reject_reordered_or_missing_trials(self):
        for archived in (True, False):
            native, data = fixture(archived)
            trials = data["triple"]["trials"]
            trials[0], trials[1] = trials[1], trials[0]
            digest = self.write(native, data)
            with self.assertRaisesRegex(ValueError, "schedule"):
                clocks.analyze(self.native, self.mtp, digest)
            trials[0], trials[1] = trials[1], trials[0]
            trials.pop()
            digest = self.write(native, data)
            with self.assertRaisesRegex(ValueError, "schedule"):
                clocks.analyze(self.native, self.mtp, digest)
