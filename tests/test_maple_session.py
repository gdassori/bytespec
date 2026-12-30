"""Offline Maple session controls. No weights, network or accelerator required."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from benchmarks import maple_session as m

AC = {"ac_online": True, "cpu_max_c": 53, "power_profile": "balanced"}


def rows(variant, speed=10):
    return [dict(model_filename=m.filename(variant), n_threads=m.THREADS, n_gpu_layers=0,
                 build_commit=m.COMMIT[:8], n_prompt=p, n_gen=g, n_depth=0,
                 n_batch=512, n_ubatch=512, samples_ns=[(p+g)*10**9 // speed] * 2)
            for p, g in m.TESTS.values()]


class MapleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        self.report = dict(conditions=[], runs=[], phase="test", files={})

    def test_model_identity_and_driver_flags(self):
        for field, bad in (("model_filename", m.filename(m.B)), ("build_commit", "deadbee"),
                           ("n_gpu_layers", 1), ("n_threads", 5), ("n_batch", 1024),
                           ("n_gen", 1), ("n_depth", 1), ("n_prompt", 128),
                           ("samples_ns", [0, 10]), ("samples_ns", [True, 2]),
                           ("samples_ns", [1])):
            value = rows(m.A)
            value[0][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                m.rates(value, m.A)
        for broken in ([], rows(m.A)[:1], rows(m.A)[::-1], [rows(m.A)[0]] * 2):
            with self.assertRaises(ValueError):
                m.rates(broken, m.A)

    def test_paired_rounds(self):
        runs = []
        for i, pair in enumerate(m.PAIRS):
            for v in pair:
                speed = ([10, 20, 40, 80] if v == m.A else [40, 20, 40, 10])[i]
                runs.append(dict(round=i, variant=v, raw=rows(v, speed)))
        for result in m.summarize(runs).values():
            self.assertEqual(result["median_tokens_per_s"], {m.A: 30, m.B: 30})
            self.assertEqual(result["paired_tq2_over_tq1"], [4, 1, 1, 0.125])
            self.assertEqual(result["median_ratio"], 1)
        for broken in (runs[:-1], [runs[1], *runs[1:]], runs[::-1]):
            with self.assertRaises(ValueError):
                m.summarize(broken)

    def test_raw_ns_and_separate_metrics(self):
        raw = rows(m.A)
        raw[0].update(samples_ns=[512000000, 256000000], avg_ts=999)
        self.assertEqual(m.rates(raw, m.A), {"pp512": 1500, "tg128": 10})

    def test_hash_failure_blocks_benchmark(self):
        path = self.work / "model"
        path.write_bytes(b"data")
        with patch.object(m.hw, "conditions", return_value=AC):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.verify(self.report, path, "0"*64)
            self.assertFalse(self.report["files"])
            m.verify(self.report, path, sha256(b"data").hexdigest())
            self.assertEqual(self.report["files"]["model"]["bytes"], 4)

    def test_low_disk_defers_before_download(self):
        with patch.object(m.shutil, "disk_usage") as space, patch.object(m, "fetch") as fetch:
            space.return_value.free = 14 * 1024**3
            with self.assertRaises(m.hw.Deferred):
                m.prepare(self.report, self.work)
            fetch.assert_not_called()

    def test_guard_terminates_on_unplug_or_unknown_power(self):
        for sample in (dict(AC, ac_online=None), dict(AC, ac_online=False)):
            with patch.object(m.hw, "conditions", side_effect=[AC, sample]), \
                    patch.object(m.subprocess, "Popen") as popen:
                proc = popen.return_value.__enter__.return_value
                proc.poll.return_value = None
                proc.communicate.side_effect = [m.subprocess.TimeoutExpired("bench", 1), (b"", b"")]
                with self.assertRaises(m.hw.Deferred):
                    m.guarded(self.report, ["bench"], self.work, 150)
                proc.kill.assert_called_once()

    def test_cpu_atom_selection_and_restoration(self):
        self.assertEqual(m.efficiency_mask("1-2,7,9-11", {0, 7, 9, 11}), [7])
        for mask in ("", "5-9", "0-3,5-2", "0-50000", "6,9-11"):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                m.efficiency_mask(mask, range(4))
        for actual, message in (([6, 8, 10, 12], "confirm"), ([6], "simulated")):
            with patch.object(Path, "read_text", return_value="6-15"), \
                    patch.object(os, "sched_getaffinity", side_effect=[range(16), actual]), \
                    patch.object(os, "sched_setaffinity") as set_cpu:
                with self.assertRaisesRegex(RuntimeError, message), m.efficiency_cores({}):
                    raise RuntimeError("simulated child failure")
                self.assertEqual(set_cpu.call_args_list[0].args, (0, [6]))
                self.assertEqual(set_cpu.call_args_list[-1].args, (0, list(range(16))))

    def test_offline_session(self):
        binary = self.work / "llama-bench"
        binary.write_text(f"#!{sys.executable}\nimport sys\nprint({json.dumps(rows(m.A))!r} "
                          f"if 'TQ1_0' in sys.argv[2] else {json.dumps(rows(m.B))!r})\n")
        binary.chmod(0o700)
        # Popen may sleep while reaping children. Only mock the supervisor's clock.
        with patch.object(m.hw, "conditions", return_value=dict(AC, cpu_max_c=98)), \
                patch.object(m, "time", wraps=time) as clock, \
                patch.object(m, "prepare", return_value=binary), \
                patch.object(Path, "read_text", side_effect=["model name : Intel 255H", "0-3"]), \
                patch.object(os, "sched_getaffinity", side_effect=[range(4), [0]]), \
                patch.object(os, "sched_setaffinity"), \
                patch.dict(os.environ, GITHUB_SHA="a"*40, GITHUB_RUN_ID="2", GITHUB_RUN_ATTEMPT="1"), \
                patch("builtins.print"):
            clock.sleep.return_value = None
            self.assertEqual(m.session(self.work), 0)
        report = json.loads((self.work / "maple.json").read_bytes())
        self.assertEqual(report["status"], "ok")
        self.assertEqual((report["schema_version"], report["affinity"]), (4, [0]))
        self.assertEqual(report["thermal_policy"], "cpu_telemetry_only")
        self.assertEqual(report["flags"][3], "1")
        self.assertEqual(report["cooldown_seconds"], 90)
        self.assertEqual([c.args for c in clock.sleep.call_args_list], [(90,)] * 8)
        self.assertEqual([r["variant"] for r in report["runs"]], [m.A, m.B, m.B, m.A] * 2)
        self.assertEqual(m.summarize(report["runs"]), report["summary"])


if __name__ == "__main__":
    unittest.main()
