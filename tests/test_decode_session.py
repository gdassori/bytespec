"""Offline controls for the single-run Vulkan/NPU supervisor and CPU receipts."""
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.native_runtime import decode_session as session, kernel_session


def evidence(hits=(0, 2, 62), *, legacy_cpu=False):
    """Each accepted position i emits i and i+1. A rejection emits just i."""
    def arm(seconds, rounds=64, pairs=0):
        step = seconds * 15_000_000
        native = [step - 150] * rounds
        budget = sum(native)
        stages = ("ple", "mixer", "recurrent", "attention", "ffn", "vocabulary")
        # Nested measurements can add up to more than the complete wall time.
        profile = dict(positions=rounds + pairs, pairs=pairs,
                       stages_ns={k: budget // 8 for k in stages}, layer_ns=[budget // 50] * 40,
                       matrices={k: dict(calls=rounds, pairs=pairs, ns=budget // 5, packed_bytes=100)
                                 for k in ("63", "66", "68")})
        if not legacy_cpu:
            profile = dict(positions=rounds + pairs, pairs=pairs, vulkan=dict(
                vendor_id=0x8086, device_id=0x7d55, device_type=1, weight_bytes=8_000_000_000,
                submissions=rounds, dispatches=rounds * 500))
        return dict(tokens=list(range(64)), elapsed_ns=seconds*10**9, tok_s=64/seconds,
                    warm_ns=100, first_token=47, step_ns=[step]*rounds,
                    target_ns=native, profile=profile)

    proposed, samples = [], []
    for i in range(64):
        sample = dict(position=i, token=i-1 if i else 47, attention_ns=50, wall_ns=51)
        if i-1 not in hits:
            if i == 63:
                break
            proposed.append(i if i in hits else 99)
            sample.update(proposal=proposed[-1], experts_ns=20, vocab_ns=9, wall_ns=80)
        samples.append(sample)
    result = dict(seed=248044, kv="fp32", method="batch-two-depth-one",
                  setup_ns=9000, target=arm(8), verified=arm(4, 64 - len(hits), len(proposed)),
                  proposed=proposed, accepted=len(hits),
                  npu=dict(requested_device="NPU", execution_devices=["NPU.0"], samples=samples))
    if legacy_cpu:
        result.update(schema_version=2, cpu_threads=6)
    else:
        result.update(schema_version=3, target_backend="vulkan")
        result["npu"].update(vocabulary="high-tier-only", vocab_rows=40960, vocab_compile_ns=[1]*5)
    return result


class DecodeSessionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        root = Path(enter(tempfile.TemporaryDirectory()))
        self.out = root / "output"
        self.out.mkdir()
        cache = root / ".cache/bytespec/models-v1"
        cache.mkdir(mode=0o700, parents=True)
        self.core = cache / sha256(b"core").hexdigest()
        self.table = cache / sha256(b"table").hexdigest()
        for path, data in ((self.core, b"core"), (self.table, b"table")):
            path.write_bytes(data)
            path.chmod(0o400)
        self.binary = root / "test-binary"
        self.binary.write_bytes(b"fixture")
        self.digest = sha256(b"fixture").hexdigest()
        enter(patch.dict(os.environ, HOME=str(root), EXPECTED_BINARY=self.digest,
                         GITHUB_SHA="a"*40, GITHUB_RUN_ID="234", GITHUB_RUN_ATTEMPT="1"))
        enter(patch.object(kernel_session, "CORE_SHA256", self.core.name))
        enter(patch.object(kernel_session, "CORE_BYTES", 4))
        enter(patch.object(session, "TABLE_BYTES", 5))
        enter(patch.dict(session.weights.PINS, {session.weights.TABLE: (self.table.name, 5)}))
        enter(patch.object(session.tqwen, "preflight", return_value="test CPU"))
        enter(patch.object(session.tqwen, "available_kib", return_value=16*1024**2))
        enter(patch.object(session.runner, "efficiency_cores", side_effect=lambda _: nullcontext()))
        enter(patch.object(os, "sched_getaffinity", return_value=set(range(6))))
        self.power = enter(patch.object(session.hw, "conditions",
                                        return_value={"ac_online": True, "cpu_max_c": None}))
        self.access = enter(patch.object(session.hw, "device_access", return_value={
            "npu": "read_write", "gpu_render_nodes": {"renderD128": "read_write"}}))
        self.setup = enter(patch.object(session, "checked_setup"))
        self.path = self.out / "decode.json"
        self.control = self.out / "target-control.json"

    def fake_worker(self, report, python, binary, core, table, output):
        self.assertTrue(python.is_absolute() and python.parent.parent.is_dir())
        self.assertEqual((binary, core, table, output), (self.binary, self.core, self.table, self.out))
        self.path.write_text(json.dumps(evidence()))
        self.control.write_text(json.dumps(evidence()["target"]))

    def receipt(self, status, worker=None):
        with patch.object(session, "worker", side_effect=worker or self.fake_worker) as invoke, \
                patch.object(session.time, "monotonic_ns", side_effect=[10, 20_000_000_010]):
            self.assertEqual(session.run(self.out, self.binary), int(status != "ok"))
        report = json.loads((self.out / "native-decode.json").read_bytes())
        self.assertEqual(report["status"], status)
        session.hw.require_telemetry_policy(report)
        self.assertTrue(report["conditions"])
        self.assertFalse(any(p.is_dir() for p in self.out.iterdir()))
        if status == "ok" or worker is not None:
            invoke.assert_called_once()
        else:
            invoke.assert_not_called()
        return report

    def test_exact_inputs_and_exclusive_receipt(self):
        report = self.receipt("ok")
        self.assertEqual(report["binary_sha256"], self.digest)
        self.assertEqual(report["core"], {"sha256": self.core.name, "bytes": 4})
        self.assertEqual(report["table"], {"sha256": self.table.name, "bytes": 5})
        self.assertEqual(report["decode_sha256"], sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(report["control_sha256"], sha256(self.control.read_bytes()).hexdigest())
        summary = report["performance"]
        self.assertEqual((summary["accepted"], summary["rejected"]), (3, 58))
        self.assertEqual(summary["speedup_vs_target"], 2)
        self.assertGreater(summary["verified_tok_s"], summary["reference_tok_s"])
        self.assertFalse(summary["matches_cpu_control"])
        self.assertFalse(summary["beats_reference"])
        with patch.object(session, "CPU_CONTROL_SHA256", summary["target_sha256"]):
            self.assertTrue(session.performance(evidence())["beats_reference"])
        self.assertEqual(self.setup.call_count, 2)
        self.assertEqual(self.setup.call_args.args[1][-len(session.hw.PACKAGES):],
                         list(session.hw.PACKAGES))
        with self.assertRaises(FileExistsError):
            session.run(self.out, self.binary)

    def test_invalid_binary(self):
        self.binary.write_bytes(b"other")
        self.receipt("failed")
        self.setup.assert_not_called()

    def test_unknown_power(self):
        self.power.return_value["ac_online"] = None
        self.receipt("deferred")
        self.access.assert_not_called()

    def test_npu_unavailable(self):
        self.access.return_value["npu"] = "denied"
        self.receipt("deferred")
        self.setup.assert_not_called()

    def test_gpu_unavailable(self):
        self.access.return_value["gpu_render_nodes"] = {"renderD128": "denied"}
        self.receipt("deferred")
        self.setup.assert_not_called()

    def test_stale_worker_output(self):
        self.path.write_text(json.dumps(evidence()))
        self.receipt("failed")
        self.setup.assert_not_called()

    def test_stale_target_control(self):
        self.control.write_text("{}")
        self.receipt("failed")
        self.setup.assert_not_called()

    def test_writable_table(self):
        self.table.chmod(0o600)
        self.receipt("deferred")
        self.setup.assert_not_called()

    def test_wrong_ple_bytes_same_size(self):
        self.table.unlink()
        self.table.write_bytes(b"other")
        self.table.chmod(0o400)
        self.receipt("failed")
        self.setup.assert_not_called()

    def test_inputs_changed_during_setup(self):
        self.setup.side_effect = lambda *_: self.core.chmod(0o600)
        report = self.receipt("failed")
        self.assertEqual(report["phase"], "dependencies")

    def test_table_replaced_during_execution(self):
        def replaced(*args):
            self.fake_worker(*args)
            self.table.unlink()
            self.table.write_bytes(b"table")
            self.table.chmod(0o400)
        report = self.receipt("failed", replaced)
        self.assertEqual(report["phase"], "verify")
        self.assertNotIn("decode_sha256", report)

    def validate_result(self, result, *, legacy_cpu=False):
        self.path.write_text(json.dumps(result))
        self.control.write_text(json.dumps(result["target"]))
        return session.validate(self.path, 20_000_000_000, legacy_cpu=legacy_cpu)

    def test_accept_reject_and_single_tail(self):
        for hits in ((), range(0, 64, 2), (0, 2, 61), (1, 4, 62)):
            with self.subTest(hits=hits):
                result = evidence(hits)
                digest, control = self.validate_result(result)
                self.assertEqual(digest, sha256(self.path.read_bytes()).hexdigest())
                self.assertEqual(control, sha256(self.control.read_bytes()).hexdigest())

    def test_independent_control_mismatch(self):
        self.control.write_text(json.dumps(evidence()["target"]))
        result = evidence()
        result["target"]["warm_ns"] += 1
        self.path.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, "control mismatch"):
            session.validate(self.path, 20_000_000_000)

    def test_placement_parity_timings_and_acceptance(self):
        proposed = evidence()["proposed"]
        for arm, key, value in (
                ("npu", "execution_devices", ["CPU", "NPU"]),
                ("target", "elapsed_ns", 0),
                ("target", "target_ns", [0] * 64),
                ("verified", "elapsed_ns", True),
                ("verified", "step_ns", [1] * 63),
                ("verified", "step_ns", [100_000_000] * 61),
                ("verified", "target_ns", [1] * 60),
                ("verified", "target_ns", [True] * 61),
                ("verified", "target_ns", [60_000_001] * 61),
                ("verified", "target_ns", [60_000_000] * 61),
                ("verified", "first_token", 0),
                ("npu", "samples", []),
                (None, "target_backend", "cpu"),
                ("npu", "vocabulary", "full"),
                ("npu", "vocab_rows", 248320),
                ("npu", "vocab_compile_ns", [1] * 31),
                (None, "method", "sequential-depth-one"),
                (None, "schema_version", 1),
                ("verified", "tok_s", float("nan")),
                ("verified", "tok_s", 8),
                ("verified", "tok_s", 61 / 4),
                ("target", "tokens", list(range(63)) + [62]),
                ("verified", "tokens", list(range(63))),
                (None, "proposed", [248320] + proposed[1:]),
                (None, "proposed", [False] + proposed[1:]),
                (None, "proposed", proposed[:-1]),
                (None, "proposed", proposed + [99]),
                (None, "accepted", 64),
                (None, "accepted", 3.0)):
            with self.subTest(arm=arm, key=key):
                result = evidence()
                (result[arm] if arm else result)[key] = value
                with self.assertRaises(ValueError):
                    self.validate_result(result)
        self.validate_result(evidence())
        with self.assertRaises(ValueError):
            session.validate(self.path, 11_999_999_999)

    def test_npu_stage_evidence_and_prefix(self):
        for i, key, value in (
                (10, "position", 3), (10, "token", 5), (10, "proposal", 40),
                (10, "experts_ns", 0), (10, "wall_ns", 78), (10, "wall_ns", 90_000_000),
                (1, "token", 1), (1, "proposal", 1), (1, "experts_ns", 1),
                (1, "attention_ns", False), (1, "wall_ns", 49), (1, "wall_ns", 71)):
            with self.subTest(i=i, key=key):
                result = evidence()
                result["npu"]["samples"][i][key] = value
                with self.assertRaises(ValueError):
                    self.validate_result(result)
        result = evidence(())
        result["npu"]["samples"].append(dict(position=63, token=62, attention_ns=50, wall_ns=51))
        with self.assertRaisesRegex(ValueError, "NPU samples"):
            self.validate_result(result)

    def test_missing_vocabulary_calls(self):
        for kind in ("66", "68"):
            for pairs in (0, 63):
                profile = evidence(legacy_cpu=True)["target"]["profile"]
                profile.update(positions=64+pairs, pairs=pairs)
                for entry in profile["matrices"].values():
                    entry["pairs"] = pairs
                profile["matrices"][kind]["calls"] = 63
                with self.assertRaisesRegex(ValueError, "matrix profile"):
                    session.validate_profile(profile, 64, pairs, 8_000_000_000)

    def test_vulkan_placement_and_work(self):
        for key, value in (("device_type", 4), ("device_type", True), ("vendor_id", 0x10de),
                           ("device_id", 55), ("submissions", 60), ("submissions", 62), ("dispatches", 61),
                           ("weight_bytes", 100), ("weight_bytes", 0)):
            with self.subTest(key=key, value=value):
                result = evidence()
                result["verified"]["profile"]["vulkan"][key] = value
                with self.assertRaises(ValueError):
                    self.validate_result(result)
        for size in (1, 6_999_999_999, session.CORE_BYTES + 1):
            result = evidence()
            for arm in ("target", "verified"):
                result[arm]["profile"]["vulkan"]["weight_bytes"] = size
            with self.assertRaisesRegex(ValueError, "Vulkan execution"):
                self.validate_result(result)
        for key in ("positions", "pairs"):
            result = evidence()
            result["verified"]["profile"][key] -= 1
            with self.assertRaisesRegex(ValueError, "batch counts"):
                self.validate_result(result)
        with self.assertRaisesRegex(ValueError, "batch counts"):
            result = evidence()
            result["target"]["profile"] = evidence(legacy_cpu=True)["target"]["profile"]
            self.validate_result(result)

    def test_legacy_cpu_requires_explicit_opt_in(self):
        self.validate_result(evidence(legacy_cpu=True), legacy_cpu=True)
        with self.assertRaisesRegex(ValueError, "workload"):
            self.validate_result(evidence(legacy_cpu=True))

    def test_native_profiles(self):
        for keys, value in (
                (("positions",), 64), (("pairs",), 60), (("pairs",), 61.0),
                (("stages_ns", "mixer"), 0), (("stages_ns", "extra"), 10),
                (("stages_ns", "attention"), 3_000_000_000),
                (("layer_ns",), [10] * 39), (("layer_ns", 1), True),
                (("layer_ns", 2), 3_000_000_000),
                (("matrices", "70"), {}), (("matrices", "68", "calls"), 0),
                (("matrices", "66", "pairs"), 60), (("matrices", "68", "pairs"), 60),
                (("matrices", "63", "pairs"), 62), (("matrices", "63", "pairs"), -1),
                (("matrices", "63", "pairs"), False),
                (("matrices", "63", "packed_bytes"), 0), (("matrices", "66", "ns"), 0),
                (("matrices", "63", "ns"), 3_000_000_000)):
            with self.subTest(keys=keys, value=value):
                result = evidence(legacy_cpu=True)
                entry = result["verified"]["profile"]
                for key in keys[:-1]:
                    entry = entry[key]
                entry[keys[-1]] = value
                with self.assertRaises(ValueError):
                    self.validate_result(result, legacy_cpu=True)
        for kind in ("66", "68"):
            result = evidence(legacy_cpu=True)
            del result["verified"]["profile"]["matrices"][kind]
            with self.assertRaisesRegex(ValueError, "matrix kinds"):
                self.validate_result(result, legacy_cpu=True)
        result = evidence(legacy_cpu=True)
        result["target"]["profile"]["matrices"]["66"]["pairs"] = 1
        with self.assertRaisesRegex(ValueError, "matrix profile"):
            self.validate_result(result, legacy_cpu=True)

    def test_cancellation_during_launch_still_cleans_up(self):
        previous = signal.getsignal(signal.SIGTERM)
        with patch.object(session.subprocess, "Popen") as popen, patch.object(os, "killpg") as kill:
            proc = popen.return_value
            proc.__enter__.return_value = proc
            proc.poll.return_value = None

            def cancel(*args, **kwargs):
                self.assertEqual(kwargs["env"]["RUNNER_TRACKING_ID"], "job-marker")
                self.assertNotIn("EXPECTED_BINARY", kwargs["env"])
                signal.raise_signal(signal.SIGTERM)
                return proc

            popen.side_effect = cancel
            report = {"phase": "decode", "conditions": []}
            with patch.dict(os.environ, RUNNER_TRACKING_ID="job-marker"):
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    session.worker(report, self.out / "bin/python", self.binary,
                                   self.core, self.table, self.out)
            kill.assert_called_once_with(proc.pid, signal.SIGKILL)
            proc.wait.assert_called_once()
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_timeout_kills_process_group_and_isolates_environment(self):
        with patch.object(session.subprocess, "Popen") as popen, \
                patch.object(os, "killpg") as kill, \
                patch.object(session.time, "monotonic", side_effect=[0, 1201]):
            proc = popen.return_value.__enter__.return_value
            proc.poll.return_value = None
            report = {"phase": "decode", "conditions": []}
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                session.worker(report, self.out / "bin/python", self.binary,
                               self.core, self.table, self.out)
            kill.assert_called_once_with(proc.pid, signal.SIGKILL)
            proc.wait.assert_called_once()
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            self.assertEqual(popen.call_args.kwargs["cwd"], session.ROOT)
            self.assertNotIn("GITHUB_SHA", popen.call_args.kwargs["env"])
            self.assertEqual(popen.call_args.args[0][1:4],
                             ["-Es", "-m", "benchmarks.native_runtime.decode_worker"])


if __name__ == "__main__":
    unittest.main()
