"""Offline controls for the single-run CPU/NPU supervisor. No device access."""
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


def evidence():
    def arm(seconds):
        return dict(tokens=list(range(64)), elapsed_ns=seconds*10**9, tok_s=64/seconds,
                    warm_ns=100, first_token=47, step_ns=[seconds*15_000_000]*64)
    proposed = list(range(63)) + [42]
    samples = [dict(position=i, token=i-1 if i else 47, proposal=p,
                    attention_ns=50, experts_ns=20, vocab_ns=9, wall_ns=80)
               for i, p in enumerate(proposed)]
    return dict(schema_version=1, seed=248044, cpu_threads=6, kv="fp32",
                method="sequential-depth-one", setup_ns=9000, target=arm(8),
                verified=arm(4), proposed=proposed, accepted=63,
                npu=dict(requested_device="NPU", execution_devices=["NPU.0"], samples=samples))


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
        self.access = enter(patch.object(session.hw, "device_access", return_value={"npu": "read_write"}))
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

    def test_placement_parity_timings_and_acceptance(self):
        self.control.write_text(json.dumps(evidence()["target"]))
        for arm, key, value in (
                ("npu", "execution_devices", ["CPU", "NPU"]),
                ("target", "elapsed_ns", 0),
                ("verified", "elapsed_ns", True),
                ("verified", "step_ns", [1] * 63),
                ("verified", "step_ns", [100_000_000] * 64),
                ("verified", "first_token", 0),
                ("npu", "samples", []),
                (None, "cpu_threads", 1),
                ("verified", "tok_s", float("nan")),
                ("verified", "tok_s", 8),
                ("target", "tokens", list(range(63)) + [62]),
                ("verified", "tokens", list(range(63))),
                (None, "proposed", list(range(63)) + [248320]),
                (None, "proposed", [False] + list(range(1, 63)) + [42]),
                (None, "accepted", 64)):
            with self.subTest(arm=arm, key=key):
                result = evidence()
                (result[arm] if arm else result)[key] = value
                self.path.write_text(json.dumps(result))
                with self.assertRaises(ValueError):
                    session.validate(self.path, 20_000_000_000)
        self.path.write_text(json.dumps(evidence()))
        with self.assertRaises(ValueError):
            session.validate(self.path, 11_999_999_999)

    def test_npu_stage_evidence_and_prefix(self):
        self.control.write_text(json.dumps(evidence()["target"]))
        for key, value in (("position", 3), ("token", 5), ("proposal", 40),
                           ("experts_ns", 0), ("wall_ns", 78), ("wall_ns", 90_000_000)):
            with self.subTest(key=key):
                result = evidence()
                result["npu"]["samples"][10][key] = value
                self.path.write_text(json.dumps(result))
                with self.assertRaises(ValueError):
                    session.validate(self.path, 20_000_000_000)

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
