"""Synthetic i915 and IMC metadata. No host device access is required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import intel_telemetry as telemetry


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sys = Path(tmp.name) / "sys"
        self.proc = Path(tmp.name) / "proc"
        self.drm = self.sys / "class/drm"
        self.pmus = self.sys / "bus/event_source/devices"
        self.pci = self.sys / "devices/pci0000:00/0000:00:02.0"
        self.proc.mkdir()
        self.drm.mkdir(parents=True)
        self.link("renderD128", self.pci)

    def link(self, name, pci):
        node = pci / "drm" / name
        node.mkdir(parents=True)
        (node / "device").symlink_to(pci)
        (self.drm / name).symlink_to(node)
        return node

    def test_render_driver(self):
        driver = self.pci / "driver"
        for name in ("i915", "xe", "unknown"):
            driver.symlink_to(self.sys / "bus/pci/drivers" / name)
            self.assertEqual(telemetry.summary(self.sys)["driver"], None if name == "unknown" else name)
            driver.unlink()

    def test_match_pci_and_prefer_render_gt(self):
        other = self.link("card0", self.pci.parent / "0000:00:03.0")
        (other / "gt_act_freq_mhz").write_text("2000")
        self.link("card3-eDP-1", self.pci)
        card = self.link("card3", self.pci)
        (card / "gt_act_freq_mhz").write_text("1600")
        (card / "gt_cur_freq_mhz").write_text("1500")
        for tile, actual, requested in (("gt0", 1150, 1400), ("gt1", 500, 650)):
            directory = card / "gt" / tile
            directory.mkdir(parents=True)
            (directory / "rps_act_freq_mhz").write_text(f"{actual}\n")
            (directory / "rps_cur_freq_mhz").write_text(f"{requested}\n")
        (self.proc / "meminfo").write_text("MemFree: 64 kB\nMemAvailable:    23456789 kB\n")
        self.assertEqual(telemetry.summary(self.sys), dict(
            render="renderD128", driver=None, card="card3", uncore_imc=None,
            gt_actual_source="class/drm/card3/gt/gt0/rps_act_freq_mhz",
            gt_requested_source="class/drm/card3/gt/gt0/rps_cur_freq_mhz"))
        with patch.object(telemetry.time, "monotonic_ns", return_value=123):
            self.assertEqual(telemetry.sample(self.sys, self.proc), dict(
                monotonic_ns=123, gt_actual_mhz=1150, gt_requested_mhz=1400,
                mem_available_kib=23456789))
        # A previous reading must not survive a removed device.
        (card / "device").unlink()
        self.assertIsNone(telemetry.summary(self.sys)["card"])
        self.assertIsNone(telemetry.sample(self.sys, self.proc)["gt_actual_mhz"])

    def test_legacy_clocks_are_independent_and_zero_is_valid(self):
        card = self.link("card11", self.pci)
        (card / "gt_cur_freq_mhz").write_text("900")
        self.assertIsNone(telemetry.sample(self.sys, self.proc)["gt_actual_mhz"])
        (card / "gt_act_freq_mhz").write_text("0\n")
        (self.proc / "meminfo").write_text("MemAvailable:\t0 kB\n")
        result = telemetry.sample(self.sys, self.proc)
        self.assertEqual(result["gt_actual_mhz"], 0)
        self.assertEqual(result["gt_requested_mhz"], 900)
        self.assertEqual(result["mem_available_kib"], 0)
        self.assertEqual(telemetry.summary(self.sys)["gt_actual_source"], "class/drm/card11/gt_act_freq_mhz")

    def test_unavailable_malformed_or_ambiguous_sources(self):
        card = self.link("card1", self.pci)
        (card / "gt_cur_freq_mhz").write_bytes(b"\xff")
        (card / "gt_act_freq_mhz").write_text("-1")
        (self.proc / "meminfo").write_text("MemFree: 1024 kB\nMemAvailable: 4 MB\n")
        result = telemetry.sample(self.sys, self.proc)
        for key in ("gt_actual_mhz", "gt_requested_mhz", "mem_available_kib"):
            self.assertIsNone(result[key])
        (card / "gt_act_freq_mhz").write_text("1250")
        with patch.object(Path, "open", side_effect=PermissionError):
            self.assertIsNone(telemetry.sample(self.sys, self.proc)["gt_actual_mhz"])
        self.link("card2", self.pci)
        self.assertIsNone(telemetry.summary(self.sys)["card"])
        self.assertIsNone(telemetry.sample(self.sys, self.proc)["gt_actual_mhz"])

    def test_read_only_imc_inventory_is_separate_from_sampling(self):
        self.pmus.mkdir(parents=True)
        self.assertEqual(telemetry.summary(self.sys)["uncore_imc"], [])
        for name, kind, events in (
            ("uncore_imc_0", "24", ["cas_count_write", "cas_count_read", "cas_count_read.scale"]),
            ("uncore_imc_free_running_1", "28", ["data_read", "data_total", "data_write"]),
            ("uncore_imc", "invalid", ["data_reads", "data_writes", "unrelated"]),
            ("uncore_imc_1", "25", None),
            ("uncore_other_0", "14", ["data_read"]),
        ):
            pmu = self.pmus / name
            pmu.mkdir()
            (pmu / "type").write_text(kind)
            if events is not None:
                (pmu / "events").mkdir()
                for event in events:
                    (pmu / "events" / event).write_text("event=0x01")
        original = Path.open
        reads = []

        def checked_open(path, mode):
            self.assertEqual(mode, "rb")
            self.assertEqual(path.name, "type")
            reads.append(path)
            return original(path, mode)

        with patch.object(Path, "open", checked_open):
            self.assertEqual(telemetry.summary(self.sys)["uncore_imc"], [
                dict(name="uncore_imc", type=None, events=["data_reads", "data_writes"]),
                dict(name="uncore_imc_0", type=24, events=["cas_count_read", "cas_count_write"]),
                dict(name="uncore_imc_1", type=25, events=None),
                dict(name="uncore_imc_free_running_1", type=28, events=["data_read", "data_total", "data_write"]),
            ])
            self.assertEqual(len(reads), 4)
            reads.clear()
            telemetry.sample(self.sys, self.proc)
            self.assertEqual(reads, [])
