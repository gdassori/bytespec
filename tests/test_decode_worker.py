"""Offline checks for the two-position Vulkan target and one-token NPU draft."""
from contextlib import nullcontext, redirect_stderr
from importlib.util import find_spec
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from benchmarks.native_runtime import decode_session, decode_worker as worker
from benchmarks.native_runtime.decode_worker import COUNT, SEED, VOCAB


def target(token, proposal=None):
    first = (token + 1, token * 3)
    bonus = (token + 2, (token + 1) * 3) if proposal == token + 1 else None
    return first, bonus


class Draft:
    def __init__(self, accepts):
        self.accepts = accepts
        self.calls = []

    def step(self, token, hidden, position):
        self.calls.append(("step", token, hidden, position))
        return (token + 1 if position in self.accepts else 0), None

    def prime(self, token, hidden, position):
        self.calls.append(("prime", token, hidden, position))

    def details(self):
        samples = []
        for method, token, _, position in self.calls:
            sample = dict(position=position, token=token, attention_ns=1, wall_ns=3)
            if method == "step":
                sample.update(experts_ns=1, vocab_ns=1,
                              proposal=token + 1 if position in self.accepts else 0)
            samples.append(sample)
        return dict(requested_device="NPU", execution_devices=["NPU"], samples=samples,
                    vocabulary="high-tier-only", vocab_rows=40960, vocab_compile_ns=[1]*5)


def profile(positions, pairs):
    return dict(positions=positions, pairs=pairs, vulkan=dict(
        vendor_id=0x8086, device_id=0x7d55, device_type=1, weight_bytes=8_000_000_000,
        submissions=positions - pairs, dispatches=500 * (positions - pairs)))


class DecodeTests(unittest.TestCase):
    def check_timing(self, arm, rounds):
        self.assertEqual(len(arm["tokens"]), 64)
        self.assertEqual(len(arm["step_ns"]), rounds)
        self.assertEqual(len(arm["target_ns"]), rounds)
        for native, elapsed in zip(arm["target_ns"], arm["step_ns"]):
            self.assertGreater(native, 0)
            self.assertLessEqual(native, elapsed)
        self.assertLessEqual(sum(arm["step_ns"]), arm["elapsed_ns"])
        self.assertEqual(arm["tok_s"], 64e9 / arm["elapsed_ns"])

    def test_accept_reject_and_odd_tail(self):
        control, proposed, accepted = worker.measure(target)
        self.assertEqual((proposed, accepted), ([], 0))
        self.assertEqual(control["first_token"], SEED + 1)
        self.assertEqual(control["tokens"], list(range(SEED + 2, SEED + 66)))
        self.check_timing(control, 64)
        for hits in (set(range(0, 64, 2)), set(), {0, 3, 61}, {1, 4, 62}):
            with self.subTest(hits=hits):
                requests = []

                def step(token, proposal=None):
                    requests.append((token, proposal))
                    return target(token, proposal)

                draft = Draft(hits)
                arm, proposed, accepted = worker.measure(step, draft)
                self.assertEqual(arm["tokens"], control["tokens"])
                self.assertEqual(accepted, len(hits))
                primed = {i + 1 for i in hits}
                rounds = [i for i in range(COUNT) if i not in primed]
                expected = {i: SEED + i + 2 if i in hits else 0 for i in rounds if i < 63}
                self.assertEqual(proposed, list(expected.values()))
                self.assertEqual(requests, [(SEED, None)] + [
                    (SEED + i + 1, expected.get(i)) for i in rounds])
                self.assertEqual(draft.calls, [
                    ("prime" if i in primed else "step", SEED + i + 1, 3 * (SEED + i), i)
                    for i in range(COUNT) if i in primed or i in expected])
                self.check_timing(arm, len(rounds))

    def test_invalid_proposal(self):
        for bad in (True, -1, VOCAB, 1.0, None, worker.NO_DRAFT):
            with self.subTest(bad=bad):
                draft = MagicMock()
                draft.step.return_value = (bad, None)
                with self.assertRaisesRegex(ValueError, "draft token"):
                    worker.measure(target, draft)

    def test_missing_or_unexpected_bonus(self):
        def broken(token, proposal=None):
            first, _ = target(token)
            if proposal is None:
                return first, None
            return first, None if proposal == first[0] else (1, 2)

        for hits in (set(), {0}):
            with self.assertRaisesRegex(RuntimeError, "bonus"):
                worker.measure(broken, Draft(hits))

    @patch("speculative.qwen4_mtp_draft.MtpDraft")
    @patch.object(worker, "native")
    def test_result_and_control(self, launch, make_draft):
        profiles = [profile(64, 0), profile(64, 32)]
        launch.side_effect = [nullcontext((target, p)) for p in profiles]
        draft = Draft(set(range(0, 64, 2)))
        make_draft.return_value = draft
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            worker.run("binary", "core", "table", output)
            decode_session.validate(output / "decode.json", 20_000_000_000)
            control = json.loads((output / "target-control.json").read_text())
            result = json.loads((output / "decode.json").read_text())
        make_draft.assert_called_once_with("core", device="NPU", high_tier_only=True)
        self.assertEqual(launch.call_args_list[0].kwargs, {"vulkan": True})
        self.assertEqual(launch.call_args_list[1].kwargs, {"verify": True, "vulkan": True})
        self.assertEqual(result["schema_version"], 3)
        self.assertEqual(result["target_backend"], "vulkan")
        self.assertEqual(result["method"], "batch-two-depth-one")
        self.assertEqual(result["target"], control)
        self.assertEqual(result["verified"]["tokens"], control["tokens"])
        self.assertEqual(result["target"]["profile"], profiles[0])
        self.assertEqual(result["verified"]["profile"], profiles[1])
        self.assertEqual(result["accepted"], 32)
        self.assertEqual(result["proposed"], control["tokens"][::2])
        self.assertEqual(result["npu"], draft.details())

    def test_parity_failure_preserves_control_and_diagnostics(self):
        for at in (SEED, SEED + 64):
            def wrong(token, proposal=None):
                if token == at:
                    return (1, 2), None
                return target(token, proposal)

            with tempfile.TemporaryDirectory() as folder, patch.object(
                    worker, "native", side_effect=[nullcontext((step, {})) for step in (target, wrong)]), \
                    patch("speculative.qwen4_mtp_draft.MtpDraft", return_value=Draft(set())):
                output = Path(folder)
                with self.assertRaisesRegex(RuntimeError, "parity"):
                    worker.run("binary", "core", "table", output)
                self.assertTrue((output / "target-control.json").exists())
                self.assertFalse((output / "decode.json").exists())
                diagnostic = json.loads((output / "parity-mismatch.json").read_text())
                self.assertEqual(diagnostic["prediction_index"], at - SEED)
                self.assertEqual((diagnostic["expected"], diagnostic["actual"]), (at + 1, 1))
                self.assertNotIn("tok_s", diagnostic)


def frame(token, value=0.75):
    return struct.pack("<I", token) + struct.pack("<f", value) * 8192


@unittest.skipUnless(find_spec("numpy"), "Framing requires NumPy")
class NativeTests(unittest.TestCase):
    def setUp(self):
        popen = patch.object(worker.subprocess, "Popen")
        self.addCleanup(popen.stop)
        self.launch = popen.start()
        self.proc = self.launch.return_value.__enter__.return_value
        self.proc.wait.return_value = 0
        self.proc.stdin = io.BytesIO()
        self.proc.stdout = io.BytesIO()
        self.record = profile(64, 0)
        self.proc.stderr = io.BytesIO(json.dumps(self.record).encode() + b"\n")

        def launch(*args, stderr, **kwargs):
            stderr.write(self.proc.stderr.getvalue())
            return self.launch.return_value

        self.launch.side_effect = launch

    def test_target_framing(self):
        self.proc.stdout = io.BytesIO(frame(111))
        with worker.native("binary", "core", "table") as (step, result):
            (token, hidden), bonus = step(SEED)
            self.assertEqual(self.launch.call_args.args[0], ["binary", "core", "--decode", "table"])
            self.assertEqual(self.proc.stdin.getvalue(), struct.pack("<I", SEED))
            self.assertEqual(token, 111)
            self.assertIsNone(bonus)
            self.assertEqual(hidden.shape, (4, 2048))
            self.assertTrue((hidden == 0.75).all())
        self.assertEqual(result, self.record)

    def test_vulkan_control_and_pair_framing(self):
        for verify in (False, True):
            self.proc.stdin = io.BytesIO()
            self.proc.stdout = io.BytesIO(frame(111) + (frame(112) + frame(113) if verify else b""))
            self.proc.stderr = io.BytesIO(json.dumps(self.record).encode() + b"\n")
            with worker.native("binary", "core", "table", vulkan=True, verify=verify) as (step, _):
                self.assertEqual(self.launch.call_args.args[0],
                                 ["binary", "core", "--vulkan-verify", "table"])
                (token, _), bonus = step(SEED)
                self.assertEqual(token, 111)
                self.assertIsNone(bonus)
                expected = struct.pack("<II", SEED, worker.NO_DRAFT)
                if verify:
                    first, bonus = step(111, 112)
                    self.assertEqual((first[0], bonus[0]), (112, 113))
                    expected += struct.pack("<II", 111, 112)
                else:
                    with self.assertRaisesRegex(ValueError, "Target-only"):
                        step(111, 112)
                self.assertEqual(self.proc.stdin.getvalue(), expected)

    def test_variable_length_verified_replies(self):
        self.proc.stdout = io.BytesIO(frame(10) + frame(11) + frame(0, 0.5) +
                                      frame(13, 0.25) + frame(14))
        with worker.native("binary", "core", "table", verify=True) as (step, _):
            self.assertEqual(self.launch.call_args.args[0], ["binary", "core", "--verify", "table"])
            for token, proposal, expected in ((SEED, None, 10), (10, 555, 11)):
                first, bonus = step(token, proposal)
                self.assertEqual(first[0], expected)
                self.assertIsNone(bonus)
            first, bonus = step(11, 0)
            self.assertEqual((first[0], bonus[0]), (0, 13))
            self.assertTrue((first[1] == 0.5).all())
            self.assertTrue((bonus[1] == 0.25).all())
            first, bonus = step(13)
            self.assertEqual(first[0], 14)
            self.assertIsNone(bonus)
            self.assertEqual(self.proc.stdin.getvalue(), struct.pack(
                "<8I", SEED, 0xFFFFFFFF, 10, 555, 11, 0, 13, 0xFFFFFFFF))

    def test_bad_replies_and_diagnostics(self):
        for raw, error in ((b"", RuntimeError), (frame(11) + frame(12)[:-1], RuntimeError),
                           (frame(VOCAB), ValueError), (frame(11) + frame(12, float("nan")), ValueError)):
            self.proc.stdout = io.BytesIO(raw)
            self.proc.stderr = io.BytesIO(b"decoder error")
            self.proc.poll.return_value = None
            with redirect_stderr(io.StringIO()) as log, self.assertRaises(error):
                with worker.native("binary", "core", "table", verify=True) as (step, _):
                    step(10, 11)
            self.assertIn("decoder error", log.getvalue())
            self.proc.kill.assert_called()
            self.proc.wait.assert_called()

    def test_unclean_shutdown(self):
        for status, trailing in ((1, b""), (0, b"unexpected")):
            self.proc.wait.return_value = status
            self.proc.stdout = io.BytesIO(trailing)
            self.proc.stderr = io.BytesIO(b"shutdown failure")
            with redirect_stderr(io.StringIO()) as log, self.assertRaisesRegex(RuntimeError, "shutdown"):
                with worker.native("binary", "core", "table"):
                    pass
            self.assertIn("shutdown failure", log.getvalue())

    def test_invalid_native_profiles(self):
        for raw in (b"", b"[]", b"{}", b"not-json", b'{"a":\n1}', b'{"a":1}' + b" " * 4090):
            self.proc.stderr = io.BytesIO(raw)
            with redirect_stderr(io.StringIO()) as log, self.assertRaises(ValueError):
                with worker.native("binary", "core", "table"):
                    pass
            self.assertLessEqual(len(log.getvalue()), 4097)


@unittest.skipUnless(find_spec("numpy"), "Framing requires NumPy")
class NativeDiagnosticsTests(unittest.TestCase):
    def test_driver_warnings_larger_than_a_pipe(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as log:
            script = Path(tmp) / "emit.py"
            script.write_text(
                "import sys\n"
                "sys.stderr.write('x' * 1048576 + '\\nMesa warning\\n')\n"
                "sys.stderr.write('{\\\"positions\\\":64}\\n')\n")
            with worker.native(sys.executable, script, "table", vulkan=True) as (_, result):
                pass
            self.assertEqual(result, {"positions": 64})
            self.assertIn("Mesa warning", log.getvalue())
            self.assertLessEqual(len(log.getvalue()), worker.PROFILE_LIMIT + 1)


if __name__ == "__main__":
    unittest.main()
