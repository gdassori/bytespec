from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from speculative.export_identity import fingerprint_export
from speculative.online_compare import compare, compare_sweep, run_exports


class Target:
    def __init__(self, prompt, offset=0):
        self.tokens = list(prompt)
        self.offset = offset

    @property
    def length(self):
        return len(self.tokens)

    def next_logits(self):
        return tuple(float(t == (self.tokens[-1] + self.offset) % 7)
                     for t in range(7))

    def append(self, tokens):
        rows = []
        for token in tokens:
            self.tokens.append(token)
            rows.append(self.next_logits())
        return rows

    def truncate(self, length):
        del self.tokens[length:]


class Draft:
    def propose(self, prefix, depth, remaining):
        return (prefix[-1],) * depth


class OnlineCompareTests(unittest.TestCase):
    settings = dict(vocab_size=7, context_limit=12, eos=6, max_new_tokens=5)

    def test_matched_fresh_requests(self):
        targets = []

        def factory(prompt):
            target = Target(prompt)
            targets.append(target)
            return target

        report = compare(factory, Draft(), (1, 2), **self.settings)
        self.assertEqual(len(targets), 2)
        self.assertIsNot(targets[0], targets[1])
        self.assertTrue(report["token_parity"])
        self.assertTrue(report["final_logits_match"])
        self.assertTrue(report["proposal_exercised"])
        self.assertEqual(report["policies"]["0"]["tokens"], [2] * 5)
        self.assertEqual(report["policies"]["1"]["accepted"], 2)
        self.assertFalse(report["execution_verified"])

    def test_depth_sweep_fresh_pairs_and_order(self):
        opened = []

        def factory(prompt):
            target = Target(prompt)
            opened.append(target)
            return target

        report = compare_sweep(factory, Draft(), (1, 2), depths=(1, 3),
                               repeats=2, **self.settings)
        self.assertEqual(len(opened), 8)
        self.assertEqual(len({id(t) for t in opened}), 8)
        self.assertEqual([p["order"] for p in report["pairs"]],
                         [[0, 1], [0, 3], [3, 0], [1, 0]])
        for pair in report["pairs"]:
            policies = pair["comparison"]["policies"]
            self.assertEqual(policies["0"]["tokens"], [2] * 5)
            self.assertEqual(policies[str(pair["depth"])]["tokens"], [2] * 5)
            self.assertTrue(pair["comparison"]["proposal_exercised"])
        self.assertFalse(report["execution_verified"])

    def test_invalid_sweep_rejected_before_factory(self):
        def factory(prompt):
            self.fail("Target should not be opened")
        for depths, repeats in (((), 1), ((0,), 1), ((1, 1), 1), ((True,), 1),
                                ((12,), 1), ((1,), 0), ((1,), True), ((1,), 11)):
            with self.subTest(depths=depths, repeats=repeats), self.assertRaises(ValueError):
                compare_sweep(factory, Draft(), (1, 2), depths=depths,
                              repeats=repeats, **self.settings)

    def test_sweep_rejects_cross_pair_output_drift(self):
        opened = []
        def factory(prompt):
            target = Target(prompt, offset=len(opened) // 2)
            opened.append(target)
            return target
        with self.assertRaisesRegex(ValueError, "across pairs"):
            compare_sweep(factory, Draft(), (1, 2), depths=(1,), repeats=2,
                          **self.settings)

    def test_invalid_generation_interval(self):
        for end in (-1, float("inf"), float("nan")):
            with patch("speculative.online_compare.perf_counter", side_effect=[0, end]):
                with self.assertRaisesRegex(ValueError, "interval"):
                    compare(Target, Draft(), (1, 2), **self.settings)

    def test_reject_divergence(self):
        targets = []

        def factory(prompt):
            target = Target(prompt, offset=len(targets))
            targets.append(target)
            return target

        with self.assertRaisesRegex(ValueError, "diverged"):
            compare(factory, Draft(), (1, 2), **self.settings)

    def test_validation_before_loading(self):
        with TemporaryDirectory() as raw:
            path = Path(raw)
            with self.assertRaisesRegex(ValueError, "Invalid pretokenized"):
                run_exports(target=path, draft=path, target_sha256="x",
                            draft_sha256="x", target_device="CPU", draft_device="CPU",
                            prompt=(6,), **self.settings)
            with self.assertRaisesRegex(ValueError, "pinned"):
                run_exports(target=path, draft=path, target_sha256="x",
                            draft_sha256="x", target_device="CPU", draft_device="CPU",
                            prompt=(1,), **self.settings)

    def test_export_loader_identity_and_device(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            target, draft = root / "target", root / "draft"
            for path in (target, draft):
                path.mkdir()
                (path / "tokenizer.json").write_bytes(b"same")
                (path / "openvino_model.xml").write_bytes(b"mock")
                (path / "openvino_model.bin").write_bytes(b"mock")
            ts = fingerprint_export(target)["sha256"]
            ds = fingerprint_export(draft)["sha256"]
            options = dict(target=target, draft=draft, target_sha256=ts, draft_sha256=ds,
                           target_device="CPU", draft_device="NPU", prompt=(2,), **self.settings)
            compiled = object()
            core = SimpleNamespace(available_devices=["CPU", "NPU.0"],
                                   compile_model=lambda path, device: compiled)
            ov = SimpleNamespace(Core=lambda: core, __version__="fake")
            genai = SimpleNamespace(__version__="fake")
            with patch.dict("sys.modules", {"openvino": ov, "openvino_genai": genai}), \
                    patch("speculative.online_compare.load_drafter", return_value=Draft()) as load, \
                    patch("speculative.online_compare.from_openvino_compiled",
                          side_effect=lambda model, prompt, **settings: Target(prompt)) as wrap:
                report = run_exports(**options)
                self.assertEqual(report["target_export_sha256"], ts)
                self.assertEqual(report["draft_device_requested"], "NPU")
                self.assertEqual(wrap.call_count, 2)
                self.assertEqual(load.call_count, 1)
                core.available_devices = ["CPU"]
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    run_exports(**options)
                core.available_devices = ["CPU", "NPU.0"]
                (draft / "tokenizer.json").write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    run_exports(**options)
                options["draft_sha256"] = fingerprint_export(draft)["sha256"]
                with self.assertRaisesRegex(ValueError, "Tokenizer"):
                    run_exports(**options)
                self.assertEqual(load.call_count, 1)


if __name__ == "__main__":
    unittest.main()

