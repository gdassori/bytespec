"""Schema, accounting, affinity and cache controls for T-Qwen4 CPU profiling."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.tqwen import session as s, summary, weights


def profile():
    def token(i, trace):
        ops = [["MUL_MAT_ID", "p5_1", "ffn_up_exps.weight", 20, 40, 12, 64],
               ["MUL_MAT_ID", "t3_2", "ffn_up_exps.weight", 50, 40, 52, 64],
               ["MUL_MAT", "u27_1", "output.weight", 10, 1, 0, 0]]
        return dict(input=i, next=i+1, logit_id=str(i+10), decode_ns=100 if trace else 90,
                    greedy_ns=10, majflt=0, minflt=1, read_bytes=0, ops=ops if trace else [])
    passes = [dict(prefill_ns=10, trace=trace, tokens=[token(i, trace) for i in range(10)])
              for trace in (False, False, True, True, False)]
    return dict(load_ns=1, mapped_shards=2, passes=passes, prompt_tokens=5)


class ProfileTests(unittest.TestCase):
    def test_exact_attribution(self):
        raw = profile()
        raw["passes"][0]["tokens"][0].update(majflt=1, read_bytes=8192, decode_ns=900)
        result = summary.summarize(raw)
        self.assertEqual(result["pass_io"][0], dict(majflt=1, minflt=10, read_bytes=8192))
        self.assertEqual(result["measured_tokens_per_mode"], 20)
        self.assertAlmostEqual(result["trace_over_plain"], 1.1)
        self.assertEqual(result["median_plain_ms"], 0.0001)
        self.assertEqual(result["mean_traced_ms"], 0.00011)
        groups = {row["group"]: row["total_ns"] for row in result["by_time"]}
        self.assertEqual(groups, {"routed T3_2": 1000, "routed P5_1": 400, "output U27_1": 200,
                                  "greedy selection": 200, "dispatch and untraced decode": 400})
        self.assertEqual(result["by_time"][0]["pass_ms"], [0.00005, 0.00005])
        self.assertEqual(result["active_products"], {"routed T3_2": 1040, "routed P5_1": 240})
        self.assertAlmostEqual(sum(row["percent"] for row in result["by_time"]), 100)

    def test_reject_mismatches_and_invalid_timings(self):
        for key, value in (("majflt", -1), ("next", 2), ("logit_id", "500"), ("decode_ns", 79),
                           ("decode_ns", True), ("ops", []), ("read_bytes", 1.5)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                raw = profile()
                raw["passes"][2]["tokens"][0][key] = value
                summary.summarize(raw)
        for case in ("trace", "repeat", "slots", "length", "missing"):
            raw = profile()
            ops = raw["passes"][3]["tokens"][0]["ops"]
            if case == "trace":
                raw["passes"][4]["trace"] = True
            if case == "repeat":
                ops.append(ops[0])
            if case == "slots":
                ops[0][5] = 65
            if case == "length":
                raw["passes"][0]["tokens"].pop()
            if case == "missing":
                raw["passes"].pop()
            with self.subTest(case=case), self.assertRaises(ValueError):
                summary.summarize(raw)

    def test_format_is_not_a_layer(self):
        self.assertEqual(summary.category("MUL_MAT", "u27_1", "attn_q.weight"), "attention projections U27_1")
        self.assertEqual(summary.category("MUL_MAT", "u27_1", "ffn_up_shexp.weight"), "shared expert U27_1")
        self.assertEqual(summary.category("MUL_MAT", "f16", "ffn_gate_inp.weight"), "router F16")
        self.assertEqual(summary.category("GET_ROWS", "q8_0", "per_layer_token_embd.weight"), "engram lookup")
        self.assertEqual(summary.category("MUL_MAT", "u27_1", "z"), "other matrix U27_1")

    def test_fail_closed_without_ac_or_on_hot_runner(self):
        for ac, temp in ((False, 70), (True, 95), (True, None)):
            with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, GITHUB_SHA="a"*40,
                    GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1"), patch("builtins.print"), \
                    patch.object(s.hw, "conditions", return_value=dict(ac_online=ac, cpu_max_c=temp)), \
                    patch.object(s, "run") as run:
                out = Path(folder)
                self.assertEqual(s.session(out, out / "missing", "0"*64), 1)
                self.assertEqual(json.loads((out / "profile.json").read_text())["status"], "deferred")
                run.assert_not_called()

    def test_cache_and_program_digest(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(s, "preflight"), \
                patch.object(s.hw, "conditions", return_value=dict(ac_online=True, cpu_max_c=40)), \
                patch.object(s.runner, "guarded") as launch:
            root = Path(folder)
            binary = root / "driver"
            binary.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "build digest"):
                s.run({}, root, binary, "0"*64)
            report = dict(files={}, conditions=[])
            key = sha256(b"expected").hexdigest()
            entry = root / key
            with patch.dict(weights.PINS, {"fixture": (key, 8)}, clear=True):
                for case, error in (("missing", FileNotFoundError), ("symlink", s.hw.Deferred),
                                    ("mode", s.hw.Deferred), ("digest", ValueError), ("ok", None)):
                    entry.unlink(missing_ok=True)
                    if case == "symlink":
                        entry.symlink_to(binary)
                    if case in ("mode", "digest", "ok"):
                        entry.write_bytes(b"expected" if case == "ok" else b"bad")
                        entry.chmod(0o600 if case == "mode" else 0o400)
                    with tempfile.TemporaryDirectory(dir=root) as work:
                        if error:
                            with self.subTest(case=case), self.assertRaises(error):
                                s.link_cached(report, root, Path(work))
                        else:
                            self.assertEqual(len(s.link_cached(report, root, Path(work))), 1)
                            self.assertEqual(report["files"]["fixture"]["sha256"], key)
            launch.assert_not_called()

    def test_complete_guarded_session(self):
        from contextlib import contextmanager
        @contextmanager
        def affinity(report):
            report["affinity"] = [6]
            yield

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out, binary = root / "session", root / "program"
            out.mkdir()
            binary.write_bytes(b"profile")
            digest = sha256(binary.read_bytes()).hexdigest()
            with patch.dict(os.environ, GITHUB_SHA="a"*40, GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1"), \
                    patch.object(s.runner, "efficiency_cores", affinity), patch("builtins.print"), \
                    patch.object(s.hw, "conditions", return_value=dict(ac_online=True, cpu_max_c=63)), \
                    patch.object(s, "preflight", return_value="expected"), patch.object(s, "time"), \
                    patch.object(s, "link_cached", return_value=["core", "table"]), \
                    patch.object(s, "available_kib", return_value=16 * 1024**2), \
                    patch.object(s.runner, "guarded", return_value=json.dumps(profile())) as invoke:
                self.assertEqual(s.session(out, binary, digest), 0)
                self.assertEqual(invoke.call_args.args[1], [str(binary), "core", "table"])
                self.assertNotIn("GITHUB_TOKEN", invoke.call_args.args[-1])
            self.assertEqual(list(out.iterdir()), [out / "profile.json"])
            result = json.loads((out / "profile.json").read_bytes())
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["summary"], summary.summarize(result["raw"]))
