"""Synthetic records for offline MTP diagnostics; no device measurements."""
from copy import deepcopy
import unittest
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from benchmarks.native_runtime.intel_mtp_diagnostics import summarize


def fixture():
    tokens = list(range(64))
    teacher = tokens.copy()
    blocks = []
    cursor = 0
    while cursor + 3 <= 64:
        winners = tokens[cursor:cursor + 3]
        proposals = winners[:2]
        if cursor == 0:
            proposals[0] = teacher[0] = 100
            proposals[1] = 101  # Discarded, even if a teacher would be correct.
        elif cursor == 1:
            proposals[1] = 102  # Reached: clean teacher alone is correct.
        elif cursor == 3:
            teacher[4] = 103  # Reached: causal proposal alone is correct.
        n = next((j + 1 for j, p in enumerate(proposals) if p != winners[j]), 3)
        blocks.append(dict(cursor=cursor, proposals=proposals, winners=winners,
                           committed=n, predict_ns=[10, 20]))
        cursor += n
    replay = dict(tokens=tokens, teacher=teacher, blocks=blocks, first_token=200,
                  state_sha256="state", hidden_sha256="hidden")
    trials = [dict(deepcopy(replay), arm="both") for _ in range(8)]
    return dict(method="causal_mtp3_grouped_fp16", mtp=deepcopy(replay),
                triple=dict(replays={"both": deepcopy(replay)}, trials=trials))


class DiagnosticsTests(unittest.TestCase):
    def test_triple_and_archived_layouts_have_the_same_contract(self):
        for arm in ("base", "down2", "planes", "gu2", "block", "experts2", "fused3",
                    "tile", "signed", "extended", "compact"):
            with self.subTest(arm=arm):
                data = fixture()
                triple = data["triple"]
                triple["replays"][arm] = triple["replays"].pop("both")
                for trial in triple["trials"]:
                    trial["arm"] = arm
                self.assertEqual(summarize(data, "triple", arm)["median_discarded_predict_ns"], 20)

    def test_verifier_only_receipt(self):
        data = fixture()
        data["method"] = "causal_mtp3_verifier_fp16"
        self.assertEqual(summarize(data, "triple", "both")["median_discarded_predict_ns"], 20)
        for section, arm in (("matched", "both"), ("delta4", "delta16"), ("correction", "corrected")):
            with self.assertRaisesRegex(ValueError, "Unsupported MTP experiment"):
                summarize(data, section, arm)

    def test_reached_and_discarded_are_distinct(self):
        report = summarize(fixture(), "triple", "both")
        first, second = report["positions"]
        self.assertEqual(first["discarded"], 0)
        self.assertEqual(first["both_wrong"], 1)
        self.assertEqual(second["discarded"], 1)
        self.assertEqual(second["teacher_only"], 1)
        self.assertEqual(second["causal_only"], 1)
        self.assertEqual(second["changed"], 2)
        for row in (first, second):
            self.assertEqual(row["reached"] + row["discarded"], report["full_blocks"])
            self.assertEqual(sum(row[k] for k in ("both_correct", "causal_only", "teacher_only",
                                                  "both_wrong")), row["reached"])
        self.assertEqual(report["median_discarded_predict_ns"], 20)
        self.assertEqual(report["median_total_predict_ns"], 30 * report["full_blocks"])

    def test_acceptance_denominators_exclude_the_serial_tail(self):
        report = summarize(fixture(), "triple", "both")
        first, second = report["positions"]
        # 1, 2, then twenty full 3-token commits, followed by a serial token.
        self.assertEqual(report["full_blocks"], 22)
        self.assertEqual(report["serial_tokens"], 1)
        self.assertEqual(report["proposals"], 44)
        self.assertEqual(report["accepted"], 41)
        self.assertEqual(report["draft_acceptance"], 41 / 44)
        self.assertEqual(report["tokens_per_full_block"], 63 / 22)
        self.assertEqual(first["accepted"], 21)
        self.assertEqual(second["accepted"], 20)
        self.assertEqual(second["accepted_per_block"], 20 / 22)
        self.assertEqual(second["accepted_when_reached"], 20 / 21)

    def test_never_reached_has_no_conditional_rate(self):
        data = fixture()
        replay = data["triple"]["replays"]["both"]
        replay["teacher"] = data["mtp"]["teacher"] = [100] * 64
        replay["blocks"] = [
            dict(cursor=i, proposals=[100, 101], winners=[i, i + 1, i + 2],
                 committed=1, predict_ns=[10, 20]) for i in range(62)
        ]
        data["triple"]["trials"] = [dict(deepcopy(replay), arm="both") for _ in range(8)]
        report = summarize(data, "triple", "both")
        first, second = report["positions"]
        self.assertEqual(first["accepted_when_reached"], 0)
        self.assertIsNone(second["accepted_when_reached"])
        self.assertEqual(second["accepted_per_block"], 0)
        self.assertEqual(report["draft_acceptance"], 0)
        self.assertEqual(report["tokens_per_full_block"], 1)
        self.assertEqual(report["serial_tokens"], 2)

    def test_global_norm_uses_its_own_teacher_but_keeps_target_state(self):
        data = fixture()
        panel = data["norm"] = data.pop("triple")
        replay = panel["replays"]["qkv_global"] = panel["replays"].pop("both")
        for trial in panel["trials"]:
            trial["arm"] = "qkv_global"
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            summarize(data, "norm", "qkv_global")
        data["method"] = "causal_mtp3_qkv_norm_fp16"
        data["mtp"]["teacher"][0] = 99
        report = summarize(data, "norm", "qkv_global")
        self.assertEqual(report["accepted"], 41)
        replay["state_sha256"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "replay control"):
            summarize(data, "norm", "qkv_global")

    def test_four_position_suffix(self):
        tokens = list(range(64))
        teacher = tokens.copy()
        blocks = []
        cursor = 0
        while cursor + 4 <= 64:
            winners = tokens[cursor:cursor + 4]
            proposals = winners[:3]
            if cursor == 0:
                proposals[0] = teacher[0] = 100
            elif cursor == 1:
                proposals[1] = 101
            elif cursor == 3:
                proposals[2] = 102
            n = next((j + 1 for j, p in enumerate(proposals) if p != winners[j]), 4)
            blocks.append(dict(cursor=cursor, proposals=proposals, winners=winners,
                               committed=n, predict_ns=[10, 20, 30]))
            cursor += n
        replay = dict(tokens=tokens, teacher=teacher, blocks=blocks, first_token=200,
                      state_sha256="state", hidden_sha256="hidden")
        data = dict(method="causal_mtp3_grouped_fp16", mtp=deepcopy(replay),
                    delta4=dict(replays={"delta16": replay},
                                trials=[dict(deepcopy(replay), arm="delta16") for _ in range(8)]))
        report = summarize(data, "delta4", "delta16")
        self.assertEqual([r["discarded"] for r in report["positions"]], [0, 1, 2])
        self.assertEqual(report["positions"][2]["teacher_only"], 1)
        self.assertEqual(report["median_discarded_predict_ns"], 80)
        self.assertEqual(report["proposals"], len(blocks) * 3)
        self.assertEqual(report["accepted"], cursor - len(blocks))
        self.assertEqual(report["tokens_per_full_block"], cursor / len(blocks))
        self.assertEqual(report["serial_tokens"], 64 - cursor)

    def test_cli_requires_exact_digest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mtp4.json"
            raw = json.dumps(fixture()).encode()
            path.write_bytes(raw)
            command = [sys.executable, "-m", "benchmarks.native_runtime.intel_mtp_diagnostics",
                       str(path), "--section", "triple", "--arm", "both", "--sha256"]
            result = subprocess.run(command + [sha256(raw).hexdigest()],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout)["timed_trials"], 8)
            result = subprocess.run(command + ["0" * 64], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Evidence digest mismatch", result.stderr)

    def test_reject_changed_discarded_prediction(self):
        data = fixture()
        data["triple"]["trials"][0]["blocks"][0]["proposals"][1] = 999
        with self.assertRaisesRegex(ValueError, "Timed rollout"):
            summarize(data, "triple", "both")

    def test_reject_incomplete_trials(self):
        data = fixture()
        data["triple"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "eight"):
            summarize(data, "triple", "both")

    def test_reject_misaligned_teacher(self):
        data = fixture()
        data["mtp"]["teacher"][0] = 111
        with self.assertRaisesRegex(ValueError, "replay control"):
            summarize(data, "triple", "both")

    def test_reject_invalid_timing(self):
        data = fixture()
        data["triple"]["trials"][0]["blocks"][0]["predict_ns"][1] = True
        with self.assertRaisesRegex(ValueError, "timing"):
            summarize(data, "triple", "both")


if __name__ == "__main__":
    unittest.main()
