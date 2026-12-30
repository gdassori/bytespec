"""Synthetic controls for independent native timing audit."""
import copy
import unittest
from statistics import median

from benchmarks.tqwen.audit_native import MODES, audit
from benchmarks.tqwen.native_summary import WORKLOADS, validate

REVISION = "a" * 40


def fixture():
    report = dict(type="tqwen_native_abba", schema_version=1, status="ok", phase="complete",
                  git_revision=REVISION, run_id="42", attempt="1", start_below_c=80,
                  stop_at_c=95, cooldown_seconds=90, conditions=[dict(ac_online=True, cpu_max_c=67, phase=phase)
                                                for phase in ("preflight", "device-discovery",
                                                              *(f"benchmark-{i}-{m}" for i, m in enumerate(MODES)))],
                  runs=[])
    raw = {}
    for index, mode in enumerate(MODES):
        gpu = mode == "vulkan"
        ns = (1_000_000_000, 500_000_000, 800_000_000, 2_000_000_000)[index]
        rows = [dict(n_threads=6, n_gpu_layers=99 if gpu else 0,
                     devices="Vulkan0" if gpu else "none", load_mode="mmap",
                     backends="Vulkan" if gpu else "CPU", gpu_info="Intel Arc" if gpu else "",
                     n_prompt=p, n_gen=g, n_depth=0, samples_ns=[ns] * 3)
                for p, g in WORKLOADS]
        stderr = "offloaded 41/41 layers to GPU" if gpu else ""
        raw[index] = (rows, stderr)
        report["runs"].append(dict(index=index, mode=mode, summary=validate(rows, mode, stderr)))
    report["summary"] = {mode: {key: median(run["summary"][key]["median_tokens_s"]
                                             for run in report["runs"] if run["mode"] == mode)
                                for key in WORKLOADS.values()} for mode in ("cpu", "vulkan")}
    return report, copy.deepcopy(raw)


class NativeAuditTests(unittest.TestCase):
    def run_audit(self, report, raw, **kwargs):
        return audit(report, raw, **dict(dict(revision=REVISION, run_id=42, attempt=1), **kwargs))

    def test_paired_and_pooled(self):
        result = self.run_audit(*fixture())
        self.assertEqual(result["paired_vulkan_over_cpu"]["tg64"], [2, 2.5])
        self.assertEqual(result["pooled_tokens_s"]["cpu"]["tg64"], 48)
        self.assertEqual(result["pooled_tokens_s"]["vulkan"]["tg64"], 104)
        self.assertIn("no independent", result["scope"])

    def test_incomplete_or_wrong_provenance(self):
        report, raw = fixture()
        for change in (dict(status="deferred"), dict(phase="preflight"), dict(attempt="2"),
                       dict(git_revision="b" * 40), dict(runs=report["runs"][:3])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_audit(dict(report, **change), raw)
        del raw[3]
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)

    def test_guard_rejection(self):
        report, raw = fixture()
        for sample in (dict(ac_online=False, cpu_max_c=67), dict(ac_online=True, cpu_max_c=95),
                       dict(ac_online=True, cpu_max_c=float("nan"))):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                self.run_audit(dict(report, conditions=[sample]), raw)
        with self.assertRaises(ValueError):
            self.run_audit(dict(report, conditions=report["conditions"][:-1]), raw)

    def test_native_hardware_managed_policy_is_separate(self):
        report, raw = fixture()
        report.update(schema_version=2, thermal_policy="native_hardware_managed",
                      start_below_c=None, stop_at_c=110)
        for sample in report["conditions"]:
            sample["cpu_max_c"] = 100
        result = self.run_audit(report, raw)
        self.assertEqual(result["thermal_policy"], "native_hardware_managed")
        self.assertEqual(result["max_observed_c"], 100)
        for bad in (dict(thermal_policy="unknown"), dict(stop_at_c=95),
                    dict(schema_version=1)):
            with self.assertRaises(ValueError):
                self.run_audit(dict(report, **bad), raw)
        no_start = dict(report)
        del no_start["start_below_c"]
        with self.assertRaises(ValueError):
            self.run_audit(no_start, raw)
        report["conditions"][0]["cpu_max_c"] = 110
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)
        report["conditions"][0].update(cpu_max_c=100, ac_online=False)
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)

    def test_v3_requires_matching_policy_and_complete_ac_history(self):
        report, raw = fixture()
        report.update(schema_version=3, thermal_policy="cpu_telemetry_only",
                      start_below_c=None, stop_at_c=None)
        for sample in report["conditions"]:
            sample["cpu_max_c"] = None
        self.assertIsNone(self.run_audit(report, raw)["max_observed_c"])
        report["conditions"][0]["cpu_max_c"] = 111
        self.assertEqual(self.run_audit(report, raw)["max_observed_c"], 111)
        for bad in (dict(thermal_policy="native_hardware_managed"), dict(stop_at_c=110),
                    dict(schema_version=2), dict(conditions=report["conditions"][:-1])):
            with self.subTest(change=list(bad)), self.assertRaises(ValueError):
                self.run_audit(dict(report, **bad), raw)
        for key in ("thermal_policy", "start_below_c", "stop_at_c"):
            malformed = dict(report)
            del malformed[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.run_audit(malformed, raw)
        missing = copy.deepcopy(report)
        del missing["conditions"][1]["cpu_max_c"]
        with self.assertRaises(ValueError):
            self.run_audit(missing, raw)
        for bad in (dict(ac_online=False), dict(ac_online=None), dict(cpu_max_c=True),
                    dict(cpu_max_c=float("nan")), dict(cpu_max_c=float("inf"))):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                malformed = copy.deepcopy(report)
                malformed["conditions"][1].update(bad)
                self.run_audit(malformed, raw)

    def test_raw_and_report_mismatch(self):
        report, raw = fixture()
        raw[1][0][0]["samples_ns"][0] += 1
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)
        report, raw = fixture()
        report["summary"]["cpu"]["pp64"] += 1
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)

    def test_gpu_fallback_and_reordered_runs(self):
        report, raw = fixture()
        raw[1] = (raw[1][0], "offloaded 40/41 layers to GPU")
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)
        report, raw = fixture()
        report["runs"][0], report["runs"][1] = report["runs"][1], report["runs"][0]
        with self.assertRaises(ValueError):
            self.run_audit(report, raw)
