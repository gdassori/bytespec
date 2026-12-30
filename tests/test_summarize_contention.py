"""Deterministic controls for offline paired contention analysis."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.run_contention import overlap_ns, summarize as summarize_intervals
from benchmarks.summarize_contention import main, summarize


def fixture():
    groups = (("CPU",), ("NPU",), ("CPU", "NPU"))
    rows = []
    for index, (solo, paired) in enumerate(((4, 2), (6, 3), (4, 3))):
        for group in groups:
            workers = {}
            for device in group:
                count = solo if len(group) == 1 else paired
                intervals = [(i * 100_000_000, i * 100_000_000 + 50_000_000)
                             for i in range(count)]
                w = summarize_intervals(intervals, 0, 1_000_000_000,
                                        2**21 if device == "CPU" else 0)
                w["throughput_ratio_to_solo"] = count / solo
                workers[device] = w
            overlap = overlap_ns([w["intervals_ns"] for w in workers.values()])
            rows.append(dict(round=index, case=list(group), status="ok", workers=workers,
                             duration_seconds=1, host_call_overlap_seconds=overlap / 1e9,
                             host_call_overlap_fraction=overlap / 1e9))
    return dict(schema_version=1, type="contention_experiment", status="ok",
                git_revision="a" * 40,
                config=dict(devices=["CPU", "NPU"], rounds=3, seconds=1, width=256,
                            size_mib=1, warmup=5, seed=3, cpu_workload="copy"),
                workloads={
                    "CPU": dict(workload="numpy_copy", source_bytes=2**20,
                                execution_verified=True, execution_devices=["CPU"]),
                    "NPU": dict(workload="synthetic_fp16_matmul_batch1", width=256,
                                execution_verified=True, execution_devices=["NPU.0"]),
                },
                observations=rows)


class PairedSummaryTests(unittest.TestCase):
    def setUp(self):
        self.report = fixture()

    def summary(self, report=None):
        return summarize(json.dumps(self.report if report is None else report).encode())

    def test_paired_statistics_not_ratio_of_unpaired_medians(self):
        raw = json.dumps(self.report).encode()
        out = summarize(raw)
        self.assertEqual(out["source_sha256"], sha256(raw).hexdigest())
        self.assertFalse(out["hardware_execution_independently_verified"])
        self.assertFalse(out["physical_dram_measured"])
        self.assertIsNone(out["confidence_interval"])
        for row in out["results"]:
            if len(row["case"]) == 2:
                self.assertEqual(row["ratios"], [0.5, 0.5, 0.75])
                self.assertEqual(row["median_ratio_to_solo"], 0.5)
                self.assertEqual(row["min_ratio_to_solo"], 0.5)
                self.assertEqual(row["max_ratio_to_solo"], 0.75)
                self.assertEqual(row["median_requests_per_second"], 3)
            else:
                self.assertEqual(row["ratios"], [1, 1, 1])

    def test_order_does_not_change_pairing(self):
        first = self.summary()["results"]
        self.report["observations"].reverse()
        self.assertEqual(self.summary()["results"], first)

    def test_bad_grid_and_status(self):
        for mode in ("missing", "duplicate", "failed", "wrong_round", "wrong_worker"):
            report = deepcopy(self.report)
            rows = report["observations"]
            if mode == "missing":
                rows.pop()
            elif mode == "duplicate":
                rows[0] = deepcopy(rows[1])
            elif mode == "failed":
                rows[0]["status"] = "no_observed_overlap"
            elif mode == "wrong_round":
                rows[0]["round"] = True
            else:
                rows[0]["workers"]["NPU"] = deepcopy(rows[0]["workers"]["CPU"])
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.summary(report)

    def test_reject_inconsistent_worker_metrics(self):
        for key, value in (("completed", 2), ("requests_per_second", 9),
                           ("median_seconds", .2), ("p95_seconds", .2),
                           ("logical_gb_s", 42), ("throughput_ratio_to_solo", .2),
                           ("intervals_ns", [[0, 10], [5, 20]]),
                           ("intervals_ns", [[0, 1_000_000_001]]),
                           ("intervals_ns", [[False, 50]]),
                           ("intervals_ns", [])):
            report = deepcopy(self.report)
            report["observations"][0]["workers"]["CPU"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.summary(report)

    def test_reject_mismatched_metadata(self):
        for key, value in (("execution_verified", False), ("execution_devices", ["CPU"]),
                           ("width", 512)):
            report = deepcopy(self.report)
            report["workloads"]["NPU"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.summary(report)
        self.report["observations"][2]["host_call_overlap_seconds"] = 0
        with self.assertRaises(ValueError):
            self.summary()

    def test_reject_invalid_configuration_and_source(self):
        for key, value in (("rounds", True), ("seconds", 0), ("devices", ["CPU", "CPU"]),
                           ("width", 0), ("seed", False)):
            report = deepcopy(self.report)
            report["config"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.summary(report)
        for key, value in (("status", "deferred"), ("git_revision", None),
                           ("schema_version", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.summary(dict(self.report, **{key: value}))
        with self.assertRaises(ValueError):
            summarize(b'{"schema_version": 1, "schema_version": 1}')

    def test_reject_nonfinite_json_constants(self):
        self.report["config"]["seconds"] = float("nan")
        with self.assertRaises(ValueError):
            self.summary()

    def test_reject_overflow_and_mapping_shaped_case(self):
        raw = json.dumps(self.report).encode()
        with self.assertRaises(ValueError):
            summarize(raw.replace(b'"seed": 3', b'"seed": 3, "extra": 1e309'))
        self.report["observations"][0]["case"] = {"CPU": True}
        with self.assertRaises(ValueError):
            self.summary()

    def test_cli_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "raw.json", Path(tmp) / "summary.json"
            source.write_text(json.dumps(self.report))
            argv = ["summary", "--input", str(source), "--output", str(out)]
            with patch("sys.argv", argv):
                main()
                self.assertEqual(json.loads(out.read_text()), self.summary())
                original = out.read_bytes()
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    main()
                self.assertEqual(out.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
