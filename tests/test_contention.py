"""Deterministic accounting tests; fakes do not represent accelerator execution."""
import threading
import time
import unittest
from unittest.mock import Mock, patch

from benchmarks import run_contention as contention


class ContentionTest(unittest.TestCase):
    def test_overlap_intersection(self):
        self.assertEqual(contention.overlap_ns([
            [(0, 10), (20, 30)], [(5, 25)], [(7, 22)]
        ]), 5)
        self.assertEqual(contention.overlap_ns([[(0, 5)], [(5, 10)]]), 0)
        self.assertEqual(contention.overlap_ns([[(0, 5)], []]), 0)
        self.assertEqual(contention.overlap_ns([[(1, 3), (4, 9)]]), 7)

    def test_window_excludes_partial_requests(self):
        result = contention.summarize(
            [(0, 12), (12, 20), (20, 30), (30, 41)], 10, 40, 60)
        self.assertEqual(result["intervals_ns"], [[2, 10], [10, 20]])
        self.assertEqual(result["completed"], 2)
        self.assertAlmostEqual(result["median_seconds"], 9e-9)
        self.assertAlmostEqual(result["p95_seconds"], 10e-9)
        self.assertAlmostEqual(result["logical_gb_s"], 4)
        with self.assertRaises(RuntimeError):
            contention.summarize([(0, 50)], 10, 40)

    def test_paired_controls_and_all_cases(self):
        workloads = {name: Mock() for name in ("CPU", "GPU", "NPU")}

        def fake_measure(selected, duration):
            return {"status": "ok", "workers": {
                name: {"requests_per_second": 120 / len(selected)}
                for name in selected
            }}

        with patch.object(contention, "measure", side_effect=fake_measure):
            report = contention.experiment(workloads, 1, 2, 2, 42)
        self.assertEqual(len(report), 14)
        for index in range(2):
            rows = [r for r in report if r["round"] == index]
            self.assertEqual({tuple(r["case"]) for r in rows},
                             set(contention.cases(tuple(workloads))))
            for row in rows:
                for metric in row["workers"].values():
                    self.assertAlmostEqual(metric["throughput_ratio_to_solo"],
                                           1 / len(row["case"]))
        for w in workloads.values():
            self.assertEqual(w.run.call_count, 16)
            self.assertEqual(w.validate.call_count, 8)

    def test_workers_really_overlap_host_calls(self):
        rendezvous = threading.Barrier(2, timeout=5)

        class FakeWorkload:
            logical_bytes = 0

            def __init__(self):
                self.first = True

            def run(self):
                if self.first:
                    self.first = False
                    rendezvous.wait()
                time.sleep(0.002)

            def validate(self):
                pass

        result = contention.measure({"A": FakeWorkload(), "B": FakeWorkload()}, 0.25)
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["host_call_overlap_seconds"], 0)
        self.assertLessEqual(result["host_call_overlap_fraction"], 1)
        self.assertEqual(set(result["workers"]), {"A", "B"})

    def test_invalid_duration(self):
        for seconds in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                contention.measure({"CPU": Mock()}, seconds)
        with self.assertRaises(ValueError):
            contention.measure({}, 1)

    def test_fake_failure_is_not_success(self):
        workload = Mock(logical_bytes=0)
        workload.run.side_effect = RuntimeError("failure")
        with self.assertRaisesRegex(RuntimeError, "failure"):
            contention.measure({"CPU": workload}, 1)

    def test_cpu_copy_if_numpy_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        workload = contention.StreamingCopy(np, 1)
        workload.run()
        workload.validate()
        self.assertEqual(workload.logical_bytes, 2 * 2**20)
        workload.destination[0] = 42
        with self.assertRaisesRegex(RuntimeError, "validation"):
            workload.validate()


if __name__ == "__main__":
    unittest.main()
