"""Exercise real files in a private temporary cache with offline download fakes."""
import errno
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from benchmarks import maple_session as maple
from benchmarks import model_cache as cache


DATA = b"offline model fixture"
HASH = sha256(DATA).hexdigest()


class ModelCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "cache"
        self.job = self.work / "model.gguf"
        self.transfer = Mock(side_effect=lambda path: path.write_bytes(DATA))
        self.check = Mock()
        self.space = patch.object(cache.shutil, "disk_usage")
        self.space.start().return_value.free = 100 * 1024**3
        self.addCleanup(self.space.stop)

    def load(self, digest=HASH):
        return cache.materialize(self.job, digest, len(DATA), self.transfer, self.check, root=self.root)

    def test_paced_fingerprint_reads_entire_file_with_unchanged_digest(self):
        # Exercise a full interval and a nonzero tail without a checkpoint.
        with self.job.open("wb") as stream:
            stream.seek(32 * 1024**2)
            stream.write(DATA)
        with patch.object(cache.time, "sleep") as sleep:
            plain = cache.fingerprint(self.job, self.check)
            sleep.assert_not_called()
            self.check.assert_called_once_with()
            self.check.reset_mock()
            paced = cache.fingerprint(self.job, self.check, paced=True)
            self.assertEqual(paced, plain)
            self.assertEqual(self.check.call_count, 4)
            sleep.assert_called_once_with(0.05)
            with self.job.open("ab") as stream:
                stream.write(b"x")
            self.assertNotEqual(cache.fingerprint(self.job, self.check, paced=True), plain)

    def test_paced_fingerprint_rechecks_around_each_pause(self):
        with self.job.open("wb") as stream:
            stream.truncate(32 * 1024**2 + 1)
        for fail_at in range(4):
            with self.subTest(fail_at=fail_at), patch.object(cache.time, "sleep") as sleep:
                check = Mock(side_effect=[None]*fail_at + [maple.hw.Deferred("stopped")])
                with self.assertRaises(maple.hw.Deferred):
                    cache.fingerprint(self.job, check, paced=True)
                self.assertEqual(check.call_count, fail_at + 1)
                self.assertEqual(sleep.call_count, int(fail_at >= 2))

    def test_hit_after_job_cleanup_and_new_digest_miss(self):
        self.assertEqual(self.load(), "miss")
        self.assertTrue(self.job.samefile(self.root / HASH))
        self.assertEqual(self.job.stat().st_mode & 0o777, 0o400)
        self.job.unlink()
        self.assertEqual(self.load(), "hit")
        self.transfer.assert_called_once()
        self.assertEqual(self.job.read_bytes(), DATA)
        self.job.unlink()
        self.transfer.side_effect = lambda path: path.write_bytes(b"replacement")
        self.assertEqual(self.load(sha256(b"replacement").hexdigest()), "miss")
        self.assertEqual(self.job.read_bytes(), b"replacement")
        self.assertEqual(self.transfer.call_count, 2)

    def test_bad_entry_is_replaced_only_with_verified_bytes(self):
        self.root.mkdir(mode=0o700)
        (self.root / HASH).write_bytes(b"corrupt")
        self.assertEqual(self.load(), "repaired")
        self.assertEqual(self.job.read_bytes(), DATA)
        self.assertEqual((self.root / HASH).read_bytes(), DATA)

    def test_failed_or_corrupt_transfer_never_published(self):
        for failure in (OSError("offline"), lambda p: p.write_bytes(b"wrong"),
                        lambda p: p.write_bytes(DATA * 2)):
            self.transfer.side_effect = failure
            with self.assertRaises((OSError, ValueError)):
                self.load()
            self.assertFalse(self.job.exists())
            self.assertFalse((self.root / HASH).exists())
            self.assertEqual(list(self.root.glob(".partial-*")), [])

    def test_interrupted_verification_does_not_publish(self):
        self.check.side_effect = [None, maple.hw.Deferred("unplugged")]
        with self.assertRaises(maple.hw.Deferred):
            self.load()
        self.assertFalse((self.root / HASH).exists())
        self.assertFalse(self.job.exists())

    def test_parallel_writer_defers_without_removing_live_transfer(self):
        with cache.locked(self.root):
            stage = self.root / ".partial-interrupted"
            stage.write_bytes(b"pending")
            with self.assertRaises(cache.CacheUnavailable):
                self.load()
            self.assertTrue(stage.exists())
            self.transfer.assert_not_called()
        self.assertEqual(self.load(), "miss")
        self.assertFalse(stage.exists())

    def test_capacity_never_evicts_active_or_unrelated_files(self):
        self.root.mkdir(mode=0o700)
        other = self.root / ("1" * 64)
        other.write_bytes(b"old")
        in_use = self.work / "in-use"
        in_use.hardlink_to(other)
        unrelated = self.root / "notes"
        unrelated.write_bytes(b"leave alone")
        with patch.object(cache, "CAPACITY", len(DATA)):
            with self.assertRaises(cache.CacheUnavailable):
                self.load()
            self.transfer.assert_not_called()
            in_use.unlink()
            self.assertEqual(self.load(), "miss")
        self.assertFalse(other.exists())
        self.assertTrue(unrelated.exists())

    def test_low_space_or_bad_key_does_not_download(self):
        cache.shutil.disk_usage.return_value.free = cache.RESERVE
        with self.assertRaises(cache.CacheUnavailable):
            self.load()
        with self.assertRaises(ValueError):
            self.load("../bad")
        self.transfer.assert_not_called()

    def test_symlink_rejected(self):
        self.root.mkdir(mode=0o700)
        (self.root / HASH).symlink_to(self.work / "unrelated")
        with self.assertRaises(cache.CacheUnavailable):
            self.load()
        self.transfer.assert_not_called()
        self.assertFalse((self.work / "unrelated").exists())

    def test_cross_volume_hit_uses_local_copy(self):
        self.load()
        self.job.unlink()
        with patch.object(os, "link", side_effect=OSError(errno.EXDEV, "different device")):
            self.assertEqual(self.load(), "hit")
        self.assertFalse(self.job.samefile(self.root / HASH))
        self.assertEqual(self.job.read_bytes(), DATA)
        self.transfer.assert_called_once()

    def test_maple_downloads_weights_once_and_runtime_per_job(self):
        def fake_curl(report, command, cwd, timeout):
            (cwd / command[command.index("-o") + 1]).write_bytes(DATA)
            return b"206\n"

        with patch.object(Path, "home", return_value=self.work), \
                patch.object(maple.hw, "conditions", return_value={"ac_online": True, "cpu_max_c": 71}), \
                patch.object(maple, "guarded", side_effect=fake_curl) as curl, patch("builtins.print"):
            for i, status in enumerate(("miss", "hit")):
                report = dict(files={}, conditions=[])
                with tempfile.TemporaryDirectory(dir=self.work) as tmp:
                    model = Path(tmp) / maple.filename(maple.A)
                    archive = Path(tmp) / "llama.tar.gz"
                    maple.fetch(report, archive, maple.RELEASE, HASH, len(DATA))
                    maple.fetch(report, model, maple.SOURCE + model.name, HASH, len(DATA), model=True)
                    self.assertEqual(model.read_bytes(), DATA)
                    self.assertEqual(report["files"][model.name]["cache"], status)
                    self.assertIs(report["files"][model.name]["downloaded"], i == 0)
                    self.assertNotIn("cache", report["files"][archive.name])
                    self.assertEqual(curl.call_count, i + 2)
