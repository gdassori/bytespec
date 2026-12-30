"""Offline byte-range and persistent prefix controls."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import model_cache as cache
from benchmarks import model_download as ranges
from benchmarks import maple_session as m


DATA = b"0123456789abcdefghi"
PIN = sha256(DATA).hexdigest()
URL = "https://example.invalid/fixture"


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / ".cache" / "bytespec" / "models-v1"
        self.stage = self.root / (".resume-" + PIN)
        self.dest = self.home / "fixture.gguf"
        self.starts = []
        self.report = dict(conditions=[], files={})
        for p in (patch.object(Path, "home", return_value=self.home),
                  patch.object(ranges, "CHUNK", 3),
                  patch.object(m.hw, "conditions", return_value=dict(ac_online=True, cpu_max_c=71)),
                  patch.object(cache.shutil, "disk_usage"), patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)
        cache.shutil.disk_usage.return_value.free = 100 * 1024**3

    def curl(self, report, command, cwd, timeout):
        self.assertEqual(command[:3], ["curl", "-q", "--parallel"])
        self.assertLessEqual(command.count("--range"), 4)
        self.assertEqual(command.count("--range"), command.count("--next") + 1)
        self.assertEqual(command.count("--range"), command.count("=https"))
        self.assertLessEqual(timeout, 900)
        for i, token in enumerate(command):
            if token == "--range":
                start, end = map(int, command[i+1].split("-"))
                self.starts.append(start)
                data = DATA[start:end+1]
                self.assertEqual(len(data), int(command[i-1]))
                Path(command[command.index("-o", i) + 1]).write_bytes(data)
        return b"206\n" * command.count("--range")

    def fetch(self, invoke, deadline=None):
        with patch.object(m, "guarded", side_effect=invoke):
            m.fetch(self.report, self.dest, URL, PIN, len(DATA), model=True, deadline=deadline)

    def test_transport_settings_on_every_range(self):
        def inspect(report, command, cwd, timeout):
            for part in " ".join(command).split(" --next "):
                args = part.split()
                self.assertIn("--http1.1", args)
                self.assertIn("--retry-all-errors", args)
                self.assertEqual(args[args.index("--retry") + 1], "2")
                self.assertEqual(args[args.index("--proto") + 1], "=https")
            return self.curl(report, command, cwd, timeout)

        self.fetch(inspect)
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertEqual(self.starts, [0, 3, 6, 9, 12, 15, 18])

    def test_second_batch_interrupted_then_resume_and_hit(self):
        def interrupted(*args):
            if self.starts:
                raise m.hw.Deferred("AC offline")
            return self.curl(*args)

        with self.assertRaises(m.hw.Deferred):
            self.fetch(interrupted)
        self.assertEqual(self.stage.read_bytes(), DATA[:12])
        self.assertFalse(self.dest.exists())
        self.assertNotIn(self.dest.name, self.report["files"])
        self.assertFalse(list(self.root.glob(".partial-*")))
        self.fetch(self.curl)
        self.assertEqual(self.starts, [0, 3, 6, 9, 12, 15, 18])
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertFalse(self.stage.exists())
        self.assertEqual(self.report["model_transfers"][self.dest.name]["initial_bytes"], 12)
        self.dest.unlink()
        self.fetch(self.fail)
        self.assertEqual(self.report["files"][self.dest.name]["cache"], "hit")
        self.assertFalse(self.report["files"][self.dest.name]["downloaded"])

    def test_recover_fully_transferred_stage_without_download(self):
        self.root.mkdir(mode=0o700, parents=True)
        self.stage.write_bytes(DATA)
        self.fetch(self.fail)
        self.assertEqual(self.report["files"][self.dest.name]["cache"], "recovered")
        self.assertFalse(self.report["files"][self.dest.name]["downloaded"])
        self.assertEqual(self.dest.read_bytes(), DATA)

    def test_bad_prefix_can_never_publish(self):
        self.root.mkdir(mode=0o700, parents=True)
        self.stage.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.fetch(self.curl)
        self.assertFalse(self.stage.exists())
        self.assertFalse(self.dest.exists())
        self.assertFalse((self.root / PIN).exists())
        self.fetch(self.curl)
        self.assertEqual(self.dest.read_bytes(), DATA)

    def test_reject_ignored_range_and_short_parts(self):
        for codes in (b"200\n" * 4, b"206\n" * 3, b"206\n" * 4):
            with self.assertRaises(ValueError):
                self.fetch(lambda *args: codes)
            self.assertFalse(self.stage.exists())
            self.assertFalse(self.dest.exists())

    def test_exhausted_window_does_not_start_transfer(self):
        with self.assertRaises(m.hw.Deferred):
            self.fetch(self.fail, deadline=0)
        self.assertFalse(self.dest.exists())

    def test_space_charge_includes_other_prefixes_and_scratch(self):
        self.root.mkdir(mode=0o700, parents=True)
        self.stage.write_bytes(DATA[:5])
        other = self.root / (".resume-" + "a" * 64)
        other.write_bytes(b"unused")
        cache.shutil.disk_usage.return_value.free = cache.RESERVE + len(DATA) - 5 + ranges.SCRATCH
        with patch.object(cache, "CAPACITY", len(DATA) + ranges.SCRATCH):
            self.fetch(self.curl)
        self.assertFalse(other.exists())
        self.assertEqual(self.starts[0], 5)
        self.assertEqual(self.dest.read_bytes(), DATA)


if __name__ == "__main__":
    unittest.main()
