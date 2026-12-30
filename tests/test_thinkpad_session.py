"""Offline safety and evidence controls. No accelerator access is required."""
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import thinkpad_session as hw


AC = {"ac_online": True, "cpu_max_c": 52, "power_profile": "balanced"}


class ThinkPadSessionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = {"phase": "probe", "conditions": [], "probes": {}, "seed": 23,
                       "git_revision": "a" * 40, "median_triple_ratio_to_solo": {}}

    def test_linux_sensors_and_missing_data(self):
        self.assertIsNone(hw.conditions(self.root)["ac_online"])
        for name, value in (("power_supply/AC/type", "Mains"),
                            ("power_supply/AC/online", "1"),
                            ("thermal/thermal_zone1/type", "x86_pkg_temp"),
                            ("thermal/thermal_zone1/temp", "51000"),
                            ("hwmon/hwmon0/name", "coretemp"),
                            ("hwmon/hwmon0/temp1_input", "65000"),
                            ("hwmon/hwmon0/temp2_input", "unavailable")):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)
        data = hw.conditions(self.root)
        self.assertIs(data["ac_online"], True)
        self.assertEqual(data["cpu_max_c"], 65)
        (self.root / "power_supply/AC/online").write_text("0")
        self.assertIs(hw.conditions(self.root)["ac_online"], False)

    def session(self, conditions, access):
        env = dict(GITHUB_SHA="a" * 40, GITHUB_RUN_ID="23", GITHUB_RUN_ATTEMPT="2",
                   GITHUB_EVENT_NAME="schedule", GITHUB_STEP_SUMMARY=str(self.root / "job.md"))
        with patch.dict(os.environ, env), patch.object(hw, "conditions", return_value=conditions), \
                patch.object(hw, "device_access", return_value={"npu": access}), patch("sys.stdout", new=io.StringIO()) as log, \
                patch("subprocess.run") as command:
            code = hw.session(self.root)
            command.assert_not_called()
        record = json.loads((self.root / "session.json").read_text())
        self.assertIn("THINKPAD_SESSION ", log.getvalue())
        self.assertEqual(record["attempt"], "2")
        self.assertEqual(record["probes"], {})
        return code, record["status"]

    def test_battery_is_deferred_without_launching_commands(self):
        self.assertEqual(self.session(dict(AC, ac_online=False), "read_write"), (0, "deferred"))

    def test_device_permission_failure_is_visible(self):
        self.assertEqual(self.session(AC, "denied"), (1, "failed"))

    def test_unknown_and_hot_conditions_fail_closed(self):
        for key, value in (("ac_online", None), ("cpu_max_c", None), ("cpu_max_c", 95)):
            with self.subTest(key=key), patch.object(hw, "conditions", return_value={**AC, key: value}):
                with self.assertRaises(hw.Deferred):
                    hw.wait_ready(self.report)

    @patch("time.sleep")
    def test_native_policy_records_heat_without_legacy_stop(self, sleep):
        report = dict(self.report, type="tqwen_native_abba", schema_version=2,
                      thermal_policy=hw.NATIVE_THERMAL_POLICY)
        sample = dict(AC, cpu_max_c=100)
        with patch.object(hw, "conditions", return_value=sample):
            hw.wait_ready(report)
            self.assertEqual(hw.check(report), 100)
        self.assertEqual([s["cpu_max_c"] for s in report["conditions"]], [100, 100])
        sleep.assert_not_called()
        for invalid in (dict(sample, ac_online=False), dict(sample, cpu_max_c=None),
                        dict(sample, cpu_max_c=110)):
            with patch.object(hw, "conditions", return_value=invalid):
                with self.assertRaises(hw.Deferred):
                    hw.check(report)
        with patch.object(hw, "conditions", return_value=sample):
            for report in (dict(self.report, thermal_policy=hw.NATIVE_THERMAL_POLICY),
                           dict(report, schema_version=1)):
                with self.assertRaises(hw.Deferred):
                    hw.check(report)

    @patch("time.sleep")
    def test_admit_71_and_just_below_80_without_waiting(self, sleep):
        for temp in (71, 79.999):
            with patch.object(hw, "conditions", return_value=dict(AC, cpu_max_c=temp)):
                hw.wait_ready(self.report)
        sleep.assert_not_called()
        self.assertEqual((hw.START_C, hw.STOP_C), (80, 95))

    @patch("time.sleep")
    def test_wait_out_transient_heat_and_defer_sustained_heat(self, sleep):
        warm = dict(AC, cpu_max_c=81)
        with patch.object(hw, "conditions", side_effect=[warm, warm, AC]):
            hw.wait_ready(self.report)
        self.assertEqual(sleep.call_count, 2)
        sleep.reset_mock()
        with patch.object(hw, "conditions", return_value=dict(AC, cpu_max_c=80)):
            with self.assertRaises(hw.Deferred):
                hw.wait_ready(self.report)
        self.assertEqual(sleep.call_count, 6)
        sleep.assert_called_with(10)

    def test_device_diagnostics_show_stale_process_groups(self):
        from types import SimpleNamespace
        (self.root / "accel").mkdir()
        (self.root / "accel/accel0").touch()
        with patch("grp.getgrnam", return_value=SimpleNamespace(gr_gid=999)), \
                patch("os.getgrouplist", return_value=[999]), patch("os.getgroups", return_value=[]), \
                patch("os.getegid", return_value=111), patch("os.access", return_value=False):
            result = hw.device_access(self.root)
        self.assertFalse(result["render_in_process"])
        self.assertTrue(result["render_on_login"])
        self.assertEqual(result["npu"], "denied")
        self.assertEqual(result["gpu_render_nodes"], {})

    @patch("subprocess.Popen")
    def test_stop_running_worker_if_host_heats_up(self, popen):
        process = popen.return_value.__enter__.return_value
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("fake", 2)
        with patch.object(hw, "conditions", side_effect=[AC, dict(AC, cpu_max_c=95)]):
            with self.assertRaises(hw.Deferred):
                hw.invoke(self.report, "python", "test.py", self.root / "result")
        process.kill.assert_called_once()

    @patch("subprocess.Popen")
    def test_timeout_stops_stuck_worker(self, popen):
        process = popen.return_value.__enter__.return_value
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("fake", 2)
        with patch.object(hw, "conditions", return_value=AC), \
                patch("time.monotonic", side_effect=[1, 155]):
            with self.assertRaisesRegex(RuntimeError, "exceeded"):
                hw.invoke(self.report, "python", "test.py", self.root / "result")
        process.kill.assert_called_once()

    @staticmethod
    def fake_result(report, python, script, path, *args):
        if script == "npu_probe.py":
            device = args[1]
            return dict(requested_device=device, execution_verified=True,
                        validation_passed=True, execution_devices=[device])
        if script == "npu_calls.py":
            device = args[1]
            return dict(git_revision=report["git_revision"], requested_device=device, results=[
                dict(width=w, execution_devices=[device], blocks=[{}] * 32,
                     summary={"mapping": {"median_ratio": 1.0}}) for w in (256, 2048)])
        from benchmarks.run_contention import cases
        rows = [dict(case=list(group), status="ok", round=i,
                     workers={d: {"throughput_ratio_to_solo": ratio} for d in group})
                for i, ratio in enumerate((0.5, 0.9, 0.6)) for group in cases(hw.DEVICES)]
        return dict(git_revision=report["git_revision"], observations=rows)

    def test_both_modes_follow_all_probes_and_cooldowns(self):
        with patch.object(hw, "invoke", side_effect=self.fake_result) as calls, \
                patch.object(hw, "conditions", return_value=AC), patch("time.sleep") as sleep:
            hw.run(self.report, "python", self.root)
        self.assertEqual([call.args[3].name for call in calls.call_args_list],
                         ["probe-CPU.json", "probe-GPU.json", "probe-NPU.json",
                          "contention-copy.json", "contention-matmul.json",
                          "calls-CPU.json", "calls-NPU.json"])
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(self.report["median_triple_ratio_to_solo"],
                         {mode: dict.fromkeys(hw.DEVICES, 0.6) for mode in ("copy", "matmul")})

    def test_request_paths_reject_wrong_device_or_partial_report(self):
        for bad in ({"execution_devices": ["CPU"]}, {"blocks": []}):
            def change(*args):
                result = self.fake_result(*args)
                if "results" in result and result["requested_device"] == "NPU":
                    result["results"][0].update(bad)
                return result

            with patch.object(hw, "invoke", side_effect=change), patch.object(hw, "conditions", return_value=AC), \
                    patch("time.sleep"), self.assertRaisesRegex(RuntimeError, "request-path"):
                hw.run(self.report, "python", self.root)

    def test_duplicate_case_cannot_replace_missing_pair(self):
        def duplicate(*args):
            result = self.fake_result(*args)
            if "observations" in result:
                rows = result["observations"]
                rows[3] = rows[4]
            return result

        with patch.object(hw, "invoke", side_effect=duplicate), \
                patch.object(hw, "conditions", return_value=AC), patch("time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                hw.run(self.report, "python", self.root)

    def test_probe_failure_blocks_all_measurements(self):
        with patch.object(hw, "invoke", return_value={
                "requested_device": "CPU", "execution_verified": False}) as call:
            with self.assertRaisesRegex(RuntimeError, "Unverified"):
                hw.run(self.report, "python", self.root)
        call.assert_called_once()

    def test_inconsistent_or_incomplete_result_blocks_success(self):
        for key, value in (("git_revision", "stale"), ("observations", [])):
            def changed(*args):
                result = self.fake_result(*args)
                if "observations" in result:
                    result[key] = value
                return result

            with self.subTest(key=key), patch.object(hw, "invoke", side_effect=changed), \
                    patch.object(hw, "conditions", return_value=AC), patch("time.sleep"):
                with self.assertRaises(RuntimeError):
                    hw.run(self.report, "python", self.root)
                self.assertEqual(self.report["median_triple_ratio_to_solo"], {})


if __name__ == "__main__":
    unittest.main()
