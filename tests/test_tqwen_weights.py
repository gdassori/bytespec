"""Offline checks for the T-Qwen4 transfer contract."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.tqwen import weights as w


def manifest():
    return dict(sha="a" * 40, siblings=[
        dict(rfilename=name, size=size, lfs=dict(sha256=digest, size=size))
        for name, (digest, size) in w.PINS.items()])


class WeightsTests(unittest.TestCase):
    def test_exact_pair_with_room_for_maple(self):
        data = manifest()
        data["siblings"].append({"rfilename": "unrelated"})
        self.assertEqual(list(w.sizes(data)), [w.CORE, w.TABLE])
        combined = sum(w.sizes(data).values()) + sum(w.runner.MODEL_BYTES.values())
        self.assertLess(combined + w.model_download.SCRATCH, w.model_cache.CAPACITY)
        self.assertIn("9.8GB", w.CORE)
        self.assertEqual(w.TABLE, w.CORE.replace("00001", "00002"))

    def test_reject_wrong_revision_size_digest_duplicates_and_missing(self):
        for key in ("sha", "size", "digest", "repeat", "missing", "oversize"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                d = manifest()
                rows = d["siblings"]
                if key == "sha":
                    d["sha"] = "main"
                if key == "size":
                    rows[0]["size"] -= 1
                if key == "oversize":
                    rows[1]["size"] = rows[1]["lfs"]["size"] = 40_000_000_000
                if key == "digest":
                    rows[1]["lfs"]["sha256"] = "0" * 64
                if key == "repeat":
                    rows.append(rows[0])
                if key == "missing":
                    rows.pop()
                w.sizes(d)

    def test_stage_and_cleanup_only_fixed_destinations(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            env = dict(GITHUB_SHA="b"*40, GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1")
            def fake_fetch(report, path, url, digest, size, **options):
                self.assertEqual((digest, size), w.PINS[path.name])
                self.assertTrue(options["model"])
                self.assertEqual(url, f"https://huggingface.co/{w.MODEL}/resolve/" + "a"*40 + "/" + path.name)
                entry = out / digest
                entry.touch()
                path.hardlink_to(entry)
            with patch.dict(os.environ, env), patch.object(Path, "home", return_value=out), \
                    patch.object(w.shutil, "disk_usage") as usage, \
                    patch.object(w.hw, "conditions", return_value=dict(ac_online=True, cpu_max_c=60)), \
                    patch.object(w.runner, "efficiency_cores"), patch("builtins.print"), \
                    patch.object(w.runner, "guarded", return_value=json.dumps(manifest())), \
                    patch.object(w.runner, "fetch", side_effect=fake_fetch) as fetch:
                usage.return_value.free = 60 * 1024**3
                self.assertEqual(w.session(out), 0)
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual(json.loads((out / "cache.json").read_text())["status"], "ok")
                self.assertTrue(all((out / digest).stat().st_nlink == 1 for digest, _ in w.PINS.values()))
