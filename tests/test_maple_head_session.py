"""Offline checks for the one-shot, cache-only ThinkPad head session."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import maple_head_session as s

AC = dict(ac_online=True, cpu_max_c=60, power_profile="performance")
CPU = "model name : Intel Core Ultra 7 255H\nflags : avx2 f16c\n"
ENV = dict(GITHUB_SHA="a"*40, GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="2")


@contextmanager
def single(report):
    report["affinity"] = [6]
    yield


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reject_missing_unsafe_and_corrupt_without_repair(self):
        expected = sha256(b"model").hexdigest()
        entry = self.root / expected
        target = self.root / "head"
        with patch.dict(s.maple.MODELS, {s.maple.B: expected}), \
                patch.dict(s.maple.MODEL_BYTES, {s.maple.B: 5}), \
                patch.object(s.hw, "conditions", return_value=AC), \
                patch.object(s.shutil, "disk_usage") as usage:
            usage.return_value.free = 10 * 1024**3
            for case, error in (("missing", FileNotFoundError), ("symlink", OSError),
                                ("writable", s.hw.Deferred), ("corrupt", ValueError)):
                entry.unlink(missing_ok=True)
                if case == "symlink":
                    entry.symlink_to(target)
                if case in ("writable", "corrupt"):
                    entry.write_bytes(b"wrong")
                    entry.chmod(0o400 if case == "corrupt" else 0o600)
                with self.subTest(case=case), self.assertRaises(error):
                    s.cached_head(dict(phase="extract", conditions=[]), self.root, target)
                self.assertFalse(target.exists())
            self.assertEqual(entry.read_bytes(), b"wrong")
            self.root.chmod(0o755)
            with self.assertRaises(s.hw.Deferred):
                s.cached_head({}, self.root, target)

    def test_session_stops_without_confirmed_ac(self):
        for sample in (dict(AC, ac_online=None), dict(AC, ac_online=False)):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ENV), \
                    patch.object(s.hw, "conditions", return_value=sample), \
                    patch.object(s, "run") as run, patch("builtins.print"):
                self.assertEqual(s.session(Path(tmp)), 1)
                run.assert_not_called()
                self.assertEqual(json.loads((Path(tmp) / "head.json").read_bytes())["status"], "deferred")

    def test_compiler_missing_and_unsupported_processor(self):
        for compiler, cpu in ((None, CPU), ("/bin/cc", CPU.replace("avx2", ""))):
            with patch.object(s.shutil, "which", return_value=compiler), \
                    patch.object(Path, "read_text", return_value=cpu), \
                    patch.object(s.maple, "guarded") as execute:
                with self.assertRaises(s.hw.Deferred):
                    s.run({}, self.root, self.root)
                execute.assert_not_called()

    def test_only_json_persists(self):
        raw = dict(rows=151936, verified_values_per_path=303872,
                   pairs=[dict(order=order, separate_ns=12, fused_ns=11) for order in s.head.ORDERS])

        def extract(report, root, target, *, ternary):
            self.assertFalse(ternary)
            target.write_bytes(b"temporary")

        def execute(report, args, work, timeout, env):
            self.assertIn(report["phase"], ("compile", "project"))
            if "--version" in args:
                return b"cc example"
            if "-o" in args:
                (work / "project").touch()
                return b""
            self.assertEqual(args, [str(work / "project"), str(work / "head.bin")])
            self.assertTrue((work / "head.bin").exists())
            return json.dumps(raw).encode()

        with patch.dict(os.environ, ENV), patch.object(s.hw, "conditions", return_value=dict(AC, cpu_max_c=None)), \
                patch.object(s, "cached_head", side_effect=extract), \
                patch.object(s.maple, "efficiency_cores", single), \
                patch.object(s.maple, "guarded", side_effect=execute), \
                patch.object(Path, "read_text", return_value=CPU), \
                patch.object(s.shutil, "which", return_value="/bin/cc"), \
                patch.object(s, "time"), patch("builtins.print"):
            self.assertEqual(s.session(self.root), 0)
        self.assertEqual(list(self.root.iterdir()), [self.root / "head.json"])
        result = json.loads((self.root / "head.json").read_bytes())
        self.assertEqual(result["summary"]["wins"], 8)
        self.assertEqual(result["status"], "ok")
        self.assertEqual((result["git_revision"], result["attempt"]), ("a"*40, "2"))

    def test_ternary_requires_vnni(self):
        with patch.object(Path, "read_text", return_value=CPU), \
                patch.object(s.maple, "guarded") as execute:
            with self.assertRaisesRegex(s.hw.Deferred, "AVX-VNNI"):
                s.run({"type": "maple_tq2"}, self.root, self.root)
            execute.assert_not_called()

    def test_ternary_isolated_from_head(self):
        raw = dict(vnni=True, rows=122880, checked_dots=1966080, checked_outputs=245760,
                   rounds=[dict(order=o, ns=[8, 6, 4, 2]) for o in s.tq.ORDERS])
        with patch.dict(os.environ, ENV), patch.object(s.hw, "conditions", return_value=AC), \
                patch.object(s, "cached_head") as extract, \
                patch.object(s.maple, "efficiency_cores", single), \
                patch.object(s.maple, "guarded", side_effect=[b"cc test", b"", b"", json.dumps(raw)]) as run, \
                patch.object(Path, "read_text", return_value=CPU.strip() + " avx_vnni"), \
                patch.object(s.shutil, "which", return_value="/bin/cc"), \
                patch.object(s, "time"), patch("builtins.print"):
            self.assertEqual(s.session(self.root, ternary=True), 0)
        self.assertTrue(extract.call_args.kwargs["ternary"])
        self.assertEqual(len(run.call_args_list), 4)
        self.assertEqual(run.call_args_list[1].args[1][-3], str(s.tq.SOURCE))
        self.assertEqual(Path(run.call_args_list[-1].args[1][-1]).name, "tq2.bin")
        self.assertEqual(list(self.root.iterdir()), [self.root / "tq2.json"])
        result = json.loads((self.root / "tq2.json").read_bytes())
        self.assertEqual(result["type"], "maple_tq2")
        self.assertEqual(result["isa_flags"], ["-mavxvnni", "-mno-avxvnni"])
        self.assertEqual(result["summary"], s.tq.summarize(raw))
