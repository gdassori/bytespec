"""Schema, accounting, affinity and cache controls for T-Qwen4 CPU profiling."""
from copy import deepcopy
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

    def test_fail_closed_without_confirmed_ac(self):
        for ac, temp in ((False, 70), (None, 95), (False, None)):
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
                    patch.object(s.hw, "conditions", return_value=dict(ac_online=True, cpu_max_c=98)), \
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



def comparison():
    raw = profile()
    passes = raw["passes"]
    raw["passes"] = [deepcopy(passes[i]) for i in (0, 1, 1, 1, 1, 2, 2, 2, 2)]
    for i, sample in enumerate(raw["passes"]):
        on = i in (2, 3, 6, 7)
        sample.update(cached=on, matrices=int(i >= 2), positions=15,
                      cache_bytes=128 if i >= 2 else 0, setup_ns=100 if i >= 2 else 0,
                      cached_rows=75 if on else 0, stock_rows=25 if on else 100)
        if on:
            for t in sample["tokens"]:
                if sample["trace"]:
                    t["ops"][2][3] = 5
                else:
                    t["decode_ns"] = 40
    return raw


class ComparisonTests(unittest.TestCase):
    def test_separate_plain_and_traced_abba(self):
        raw = comparison()
        raw["passes"][4]["tokens"][0]["decode_ns"] += 500
        result = summary.compare_u27(raw)
        self.assertEqual(result["pair_speedups"], [2, 3])
        self.assertEqual(result["speedup"], 2.5)
        self.assertEqual(result["cached"]["u27_mean_ms"], 5e-6)
        self.assertEqual(result["cached"]["u27_by_name_ms"], {"output.weight": 5e-6})
        self.assertEqual((result["total_rows"], result["cached_rows"]), (100, 75))
        for temperatures in ([None, 98, None], [None, None]):
            conditions = [dict(ac_online=True, cpu_max_c=t) for t in temperatures]
            compact = s.evidence(dict(conditions=conditions, summary=result, raw=raw))
            self.assertIsNone(compact["first_c"])
            self.assertEqual(compact["peak_c"], temperatures[1])
        self.assertEqual(compact["passes"][2]["wall_ns"], [50]*10)
        self.assertEqual(compact["passes"][6]["u27_ns"], [5]*10)
        self.assertEqual(compact["comparison"]["speedup"], 2.5)

    def test_reject_unmatched_runs_and_broken_cache(self):
        for i, changes in ((0, dict(cached=True)), (1, dict(cache_bytes=128)),
                           (2, dict(cached_rows=0, stock_rows=100)), (2, dict(setup_ns=0)),
                           (3, dict(cache_bytes=4*1024**3)), (4, dict(matrices=0)),
                           (5, dict(stock_rows=101)), (6, dict(positions=14)),
                           (7, dict(cached_rows=90, stock_rows=10)), (8, dict(trace=False))):
            raw = comparison()
            raw["passes"][i].update(changes)
            with self.subTest(i=i, changes=changes), self.assertRaises(ValueError):
                summary.compare_u27(raw)
        for case in ("short", "logits", "missing", "name", "oversize"):
            raw = comparison()
            sample = raw["passes"][6]["tokens"][0]
            if case == "short":
                raw["passes"].pop()
            if case == "logits":
                sample["logit_id"] = "2"
            if case == "missing":
                sample["ops"].pop()
            if case == "name":
                sample["ops"][2][2] = "unexpected"
            if case == "oversize":
                for p in raw["passes"][2:]:
                    p["cache_bytes"] = 4 * 1024**3
            with self.subTest(case=case), self.assertRaises(ValueError):
                summary.compare_u27(raw)

    def test_require_headroom_and_opt_in(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, TQWEN_COMPARE_U27="1"), \
                patch.object(s, "preflight"), patch.object(s, "time"), \
                patch.object(s, "link_cached", return_value=["core", "table"]), \
                patch.object(s, "available_kib", return_value=17*1024**2) as mem, \
                patch.object(s.runner, "guarded", return_value=json.dumps(comparison())) as launch:
            work = Path(folder)
            binary = work / "driver"
            binary.write_bytes(b"fixture")
            digest = sha256(binary.read_bytes()).hexdigest()
            with self.assertRaises(s.hw.Deferred):
                s.run({}, work, binary, digest)
            launch.assert_not_called()
            mem.return_value = 18 * 1024**2
            report = {}
            s.run(report, work, binary, digest)
            self.assertEqual(launch.call_args.args[1], [str(binary), "core", "table", "--compare-u27"])
            self.assertEqual(report["type"], "tqwen_cpu_u27_abba")
            self.assertEqual(report["summary"]["speedup"], 2)
