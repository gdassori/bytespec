"""Run the Python evidence checks on the trial JSON written by record.rs."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks.native_runtime import intel_kv
from benchmarks.native_runtime.decode_worker import SEED
from benchmarks.native_runtime.intel_mtp_session import _TIMED, _check_draft

FIXTURE = Path(__file__).resolve().parents[1] / "runtime/intel/record_fixture.json"


class RustRecordTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(FIXTURE.read_text())
        trial = self.data["trials"][0]
        self.expected = [99, *range(100, 164)]
        self.teacher = self.expected[1:]
        for block in trial["blocks"]:
            self.teacher[block["cursor"]] = block["proposals"][0]

    def check(self, trial, previous):
        stats, blocks, _ = _check_draft(trial, self.expected, self.teacher, True, 3)
        # The fixture uses 1585 serial and 1600 B3 commands.
        end = intel_kv._timing(trial, 1585, previous, submissions=stats["submissions"],
                               extra_dispatches=15*len(blocks))
        return stats, end

    def test_python_accepts_rust_trials(self):
        self.assertEqual(self.data["seed"], SEED)
        self.assertEqual(self.data["backend"], "level_zero")
        previous = 9000
        for trial in self.data["trials"]:
            self.assertEqual(set(trial), _TIMED | {"blocks", "draft_dispatches"})
            self.assertEqual(intel_kv._predictions(trial), self.expected)
            stats, previous = self.check(trial, previous)
            self.assertEqual(stats, dict(submissions=33, proposals=64, accepted=31, serial_steps=1,
                                         committed_1_to_3=[11, 11, 10]))

    def test_python_rejects_changed_rust_trial(self):
        for key in ("draft_dispatches", "dispatches", "submissions", "tok_s"):
            trial = deepcopy(self.data["trials"][0])
            trial[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(trial, 9000)


if __name__ == "__main__":
    unittest.main()
