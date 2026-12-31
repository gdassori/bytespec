"""Synthetic IMC metadata and perf reads. No host PMU access."""
import ctypes as ct
import errno
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from benchmarks.native_runtime import intel_imc as imc


class IMCTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.object(imc, "_SYS", root))
        self.enterContext(patch.object(imc.sys, "platform", "linux"))
        self.enterContext(patch.object(imc.os, "uname", return_value=SimpleNamespace(machine="x86_64")))
        online = root / "devices/system/cpu/online"
        online.parent.mkdir(parents=True)
        online.write_text("2-7,9\n")
        for i in (0, 1):
            pmu = root / "bus/event_source/devices" / f"uncore_imc_free_running_{i}"
            (pmu / "events").mkdir(parents=True)
            (pmu / "format").mkdir()
            (pmu / "type").write_text(str(33+i))
            (pmu / "cpumask").write_text("0,3-4" if i == 0 else "1,9")
            (pmu / "format/event").write_text("config:0-7")
            (pmu / "format/umask").write_text("config:8-15")
            for name, umask in (("data_read", "0x20"), ("data_write", "0x21")):
                path = pmu / "events" / name
                path.write_text(f"event=0xff,umask={umask}\n")
                path.with_suffix(".scale").write_text("6.103515625e-5\n" if i == 0 else "0.0001220703125")
                path.with_suffix(".unit").write_text("MiB\n")
        self.pmu = pmu
        self.open = self.enterContext(patch.object(imc, "_open", side_effect=[11, 12, 13, 14]))
        self.close = self.enterContext(patch.object(imc.os, "close"))

    def test_two_independent_windows_and_complete_counts(self):
        readings = [struct.pack("<QQQ", 99 + t*n, t*1000, t*1000)
                    for t in (1, 2, 5, 7) for n in (10, 20, 30, 40)]
        with imc.Counter() as counter, patch.object(imc.os, "read", side_effect=readings) as read, \
                patch.object(imc.time, "monotonic_ns", side_effect=[1000, 2000, 5000, 7000]):
            self.assertEqual(counter.status, {"status": "ok", "scope": "system_wide_imc"})
            for window in (1, 2):
                before = counter.snapshot()
                delta = counter.delta(before, counter.snapshot())
                self.assertEqual(delta["status"], "ok")
                self.assertEqual(delta["elapsed_ns"], 1000*window)
                self.assertEqual(delta["read_bytes"], (10*64+30*128)*window)
                self.assertEqual(delta["write_bytes"], (20*64+40*128)*window)
                self.assertEqual(delta["read_mib"], delta["read_bytes"]/2**20)
                self.assertEqual(delta["write_mib"], delta["write_bytes"]/2**20)
                self.assertEqual([e["cpu"] for e in delta["events"]], [3, 3, 9, 9])
                self.assertEqual([e["raw"] for e in delta["events"]], [10*window, 20*window, 30*window, 40*window])
                self.assertEqual(delta["events"][0]["config"], 0x20ff)
                self.assertEqual(delta["events"][1]["config"], 0x21ff)
            self.assertEqual(read.call_args_list, [call(fd, 24) for fd in range(11, 15)]*4)
        self.assertEqual(self.close.call_args_list, [call(fd) for fd in (14, 13, 12, 11)])

    def test_permission_error_closes_partial_set(self):
        self.open.side_effect = [11, PermissionError(errno.EACCES, "denied")]
        with imc.Counter() as counter:
            result = counter.delta(counter.snapshot(), counter.snapshot())
            self.assertEqual(result, dict(status="disabled", scope="system_wide_imc",
                                          reason="perf_event_open", errno=errno.EACCES))
        self.close.assert_called_once_with(11)

    def test_bad_metadata_prevents_any_opens(self):
        for name, data in (("events/data_read", "event=0xff,umask=0x20,extra=1"),
                           ("events/data_write", "event=0xff,umask=0x20"),
                           ("events/data_read.unit", "MB"), ("events/data_read.scale", "NaN"),
                           ("events/data_read.scale", "0.3"), ("type", "33"), ("cpumask", "0-1"),
                           ("cpumask", "2-1"), ("format/umask", "config:16-23"),
                           ("events/data_write.scale", "1"*4097), ("events/data_write.unit", None)):
            with self.subTest(name=name, data=data):
                path = self.pmu / name
                old = path.read_bytes()
                if data is None:
                    path.unlink()
                else:
                    path.write_text(data)
                with imc.Counter() as counter:
                    self.assertEqual(counter.status["reason"], "metadata")
                    self.assertIsNone(counter.snapshot())
                path.write_bytes(old)
        self.open.assert_not_called()

    def test_unsupported_platform_and_short_read(self):
        with patch.object(imc.sys, "platform", "darwin"), imc.Counter() as disabled:
            self.assertEqual(disabled.status["reason"], "unsupported_platform")
        self.open.assert_not_called()
        with imc.Counter() as counter, patch.object(imc.os, "read", return_value=bytes(16)):
            self.assertIsNone(counter.snapshot())
            self.assertEqual(counter.status["reason"], "read")
        self.assertEqual(self.close.call_count, 4)

    def test_multiplexed_or_invalid_intervals_do_not_report_bytes(self):
        with imc.Counter() as counter:
            start = (1000, [(5, 100, 100)]*4)
            for reading, reason in (((9, 200, 180), "multiplexed"), ((9, 200, 100), "invalid_delta"),
                                    ((4, 200, 200), "invalid_delta"), ((9, 200, 201), "invalid_delta")):
                result = counter.delta(start, (1100, [(9, 200, 200)]*3 + [reading]))
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["events"][-1]["running_ns"], reading[2]-100)
                self.assertNotIn("read_bytes", result)
                self.assertNotIn("write_bytes", result)


class PerfABITests(unittest.TestCase):
    def test_counting_only_fd_cloexec_and_errno(self):
        with patch.object(imc.ct, "CDLL") as library:
            syscall = library.return_value.syscall
            syscall.return_value = 21
            event = dict(type=33, config=0x20ff, cpu=3)
            self.assertEqual(imc._open(event), 21)
            number, attr, pid, cpu, group, flags = syscall.call_args.args
            self.assertEqual((number, pid, cpu, group, flags), (298, -1, 3, -1, 8))
            self.assertEqual(ct.string_at(attr, 64), struct.pack("<IIQQQQ24x", 33, 64, 0x20ff, 0, 0, 3))
            syscall.return_value = -1
            with patch.object(imc.ct, "get_errno", return_value=errno.EPERM), self.assertRaises(PermissionError):
                imc._open(event)
