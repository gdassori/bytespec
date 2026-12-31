import copy
import hashlib
import json
import random
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from benchmarks.external_parity import compare, compare_logits


def trace(engine):
    return dict(schema_version=1, engine=engine, revision=("a" if engine == "bytespec" else "e")*40,
                core_sha256="b"*64, ple_sha256="c"*64, tokenizer_sha256="d"*64,
                vocab_size=3, seed=[1, 0], rows=[
                    dict(position=1, forced_next=2, logits=[0., 1., 2.]),
                    dict(position=2, forced_next=1, logits=[2., 2., -1.])])


def workload():
    return dict(schema_version=1, native_revision="a"*40, oracle_revision="e"*40,
                core_sha256="b"*64, ple_sha256="c"*64, tokenizer_sha256="d"*64,
                vocab_size=3, seed=[1, 0], forced_next=[2, 1], atol=0., rtol=0.)


class ParityTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = trace("bytespec"), trace("external-oracle")
        self.workload = workload()

    def compare(self, atol=0., rtol=0.):
        return compare(self.a, self.b, atol=atol, rtol=rtol, expected_rows=2, workload=self.workload)

    def test_exact_and_tie(self):
        result = self.compare()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["rows"][1]["native_top1"], 0)

    def test_same_token_wrong_logits(self):
        self.a["rows"][0]["logits"][0] = -1.
        self.assertEqual(self.compare()["status"], "fail")

    def test_near_tie_different_token(self):
        self.a["rows"][1]["logits"][1] += .001
        self.workload["atol"] = .01
        self.assertEqual(self.compare(atol=.01)["status"], "fail")

    def test_tolerance(self):
        self.a["rows"][0]["logits"][2] += .001
        self.workload["rtol"] = .001
        self.assertEqual(self.compare(rtol=.001)["status"], "pass")

    def test_provenance(self):
        for key in ("core_sha256", "ple_sha256", "tokenizer_sha256"):
            with self.subTest(key=key):
                self.b = copy.deepcopy(trace("external-oracle"))
                self.b[key] = "e"*64
                with self.assertRaises(ValueError):
                    self.compare()

    def test_prefix(self):
        self.b["rows"][0]["forced_next"] = 0
        with self.assertRaises(ValueError):
            self.compare()

    def test_incomplete(self):
        self.b["rows"].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_both_truncated(self):
        self.a["rows"].pop()
        self.b["rows"].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_invalid_rows(self):
        for field, value in [("position", True), ("position", 8), ("forced_next", True),
                             ("logits", [0., 1.]), ("logits", [0., 1., float("nan")]),
                             ("logits", [0., 1., True])]:
            with self.subTest(field=field, value=value):
                self.b = trace("external-oracle")
                self.b["rows"][0][field] = value
                with self.assertRaises(ValueError):
                    self.compare()

    def test_common_mode_wrong_workload(self):
        for key, value in [("seed", [0, 1]), ("core_sha256", "f"*64),
                           ("ple_sha256", "f"*64), ("tokenizer_sha256", "f"*64)]:
            with self.subTest(key=key):
                self.setUp()
                self.a[key] = self.b[key] = value
                with self.assertRaises(ValueError):
                    self.compare()
        self.setUp()
        self.a["rows"][0]["forced_next"] = self.b["rows"][0]["forced_next"] = 0
        with self.assertRaises(ValueError):
            self.compare()

    def test_wrong_revisions(self):
        for role in ("a", "b"):
            with self.subTest(role=role):
                self.setUp()
                getattr(self, role)["revision"] = "f"*40
                with self.assertRaises(ValueError):
                    self.compare()

    def test_invalid_workload(self):
        for key, value in [("schema_version", True), ("vocab_size", 3.0),
                           ("seed", [True, 0]), ("forced_next", [2]),
                           ("forced_next", [2, True]), ("native_revision", None)]:
            with self.subTest(key=key):
                self.workload = workload()
                self.workload[key] = value
                with self.assertRaises(ValueError):
                    self.compare()

    def test_cli_binds_raw_workload_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("native", "oracle", "workload")]
            for path, obj in zip(paths, (self.a, self.b, self.workload)):
                path.write_text(json.dumps(obj), encoding="utf-8")
            command = [sys.executable, "-m", "benchmarks.external_parity", str(paths[0]),
                       str(paths[1]), "--atol", "0", "--rtol", "0", "--expected-rows", "2"]
            missing = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(missing.returncode, 2)
            command += ["--native-trace-sha256", hashlib.sha256(paths[0].read_bytes()).hexdigest(),
                        "--oracle-trace-sha256", hashlib.sha256(paths[1].read_bytes()).hexdigest(),
                        "--workload", str(paths[2])]
            unpinned = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(unpinned.returncode, 2)
            command += ["--workload-sha256", hashlib.sha256(paths[2].read_bytes()).hexdigest()]
            complete = subprocess.run(command, capture_output=True, text=True, check=True)
            report = json.loads(complete.stdout)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["workload_sha256"], hashlib.sha256(paths[2].read_bytes()).hexdigest())
            # Even a semantically equivalent reserialization changes the raw receipt.
            paths[2].write_text(json.dumps(self.workload, indent=2), encoding="utf-8")
            altered = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(altered.returncode, 2)
            self.assertIn("Workload digest mismatch", altered.stderr)
            self.workload["forced_next"] = [0, 1]
            paths[2].write_text(json.dumps(self.workload), encoding="utf-8")
            invalid = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Workload digest mismatch", invalid.stderr)
            # A matching digest does not replace semantic workload validation.
            command[-1] = hashlib.sha256(paths[2].read_bytes()).hexdigest()
            invalid = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Unexpected workload forced sequence", invalid.stderr)

    def test_cli_binds_both_trace_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("native", "oracle", "workload")]
            for path, obj in zip(paths, (self.a, self.b, self.workload)):
                path.write_text(json.dumps(obj), encoding="utf-8")
            command = [sys.executable, "-m", "benchmarks.external_parity", str(paths[0]), str(paths[1]),
                       "--atol", "0", "--rtol", "0", "--expected-rows", "2", "--workload", str(paths[2]),
                       "--workload-sha256", hashlib.sha256(paths[2].read_bytes()).hexdigest()]
            missing = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(missing.returncode, 2)
            command += ["--native-trace-sha256", hashlib.sha256(paths[0].read_bytes()).hexdigest(),
                        "--oracle-trace-sha256", hashlib.sha256(paths[1].read_bytes()).hexdigest()]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["status"], "pass")
            for i, role in enumerate(("Native", "Oracle")):
                with self.subTest(role=role):
                    original = paths[i].read_bytes()
                    paths[i].write_bytes(original + b"\n")
                    changed = subprocess.run(command, capture_output=True, text=True, check=False)
                    self.assertEqual(changed.returncode, 2)
                    self.assertIn(f"{role} trace digest mismatch", changed.stderr)
                    self.assertFalse(changed.stdout)
                    paths[i].write_bytes(original)

    def test_workload_tolerances_cannot_be_relaxed(self):
        self.a["rows"][0]["logits"][0] = -1.
        for atol, rtol in ((10., 0.), (0., 10.)):
            with self.subTest(atol=atol, rtol=rtol):
                with self.assertRaisesRegex(ValueError, "Unexpected workload (atol|rtol)"):
                    self.compare(atol=atol, rtol=rtol)
        self.assertEqual(self.compare()["status"], "fail")

    def test_invalid_pinned_tolerances(self):
        for key in ("atol", "rtol"):
            for value in (None, True, -1., float("inf"), float("nan"), "0"):
                with self.subTest(key=key, value=value):
                    self.workload = workload()
                    self.workload[key] = value
                    with self.assertRaisesRegex(ValueError, f"Invalid workload {key}"):
                        self.compare()

    def test_bad_tolerance(self):
        for value in (float("inf"), -1, True):
            with self.assertRaises(ValueError):
                self.compare(atol=value)


class StreamingReductionTests(unittest.TestCase):
    def test_reference(self):
        rng = random.Random(229)
        for size in (3, 32, 151936):
            x = [rng.randrange(-32, 33) / 8 for _ in range(size)]
            y = [v + rng.randrange(-2, 3) / 8 for v in x]
            for atol, rtol in ((0., 0.), (.125, .01), (.25, .02)):
                errors = [abs(u-v) for u, v in zip(x, y)]
                limits = [atol+rtol*abs(v) for v in y]
                expected = dict(native_top1=max(range(size), key=x.__getitem__),
                                oracle_top1=max(range(size), key=y.__getitem__),
                                max_abs=max(errors),
                                max_abs_token=max(range(size), key=errors.__getitem__),
                                violations=sum(e > t for e, t in zip(errors, limits)),
                                first_violation_token=next((i for i, (e, t) in
                                    enumerate(zip(errors, limits)) if e > t), None))
                self.assertEqual(compare_logits(x, y, atol=atol, rtol=rtol), expected)

    def test_diagnostic_ties_and_shape(self):
        result = compare_logits([0., 2., 2.], [0., 0., 0.], atol=0., rtol=0.)
        self.assertEqual(result["max_abs_token"], 1)
        self.assertEqual(result["first_violation_token"], 1)
        equal = compare_logits([0., 0.], [0., 0.], atol=0., rtol=0.)
        self.assertEqual(equal["max_abs_token"], 0)
        self.assertIsNone(equal["first_violation_token"])
        for x, y in (([], []), ([1.], [1., 2.]), ([1., 2.], [1.])):
            with self.assertRaisesRegex(ValueError, "Incomplete logit pair"):
                compare_logits(x, y, atol=0., rtol=0.)

    def test_overflow(self):
        for x, y, atol, rtol in (([1e308, 0.], [-1e308, 0.], 0., 0.),
                                 ([1e308, 0.], [1e308, 0.], 0., 2.)):
            with self.assertRaisesRegex(ValueError, "Nonfinite error or tolerance"):
                compare_logits(x, y, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
