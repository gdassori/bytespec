"""Deterministic controls for synthetic probe-budget drift replay."""
import unittest

from speculative.budget_regime_replay import Phase, SCENARIOS, compare_scenario


class BudgetRegimeReplayTests(unittest.TestCase):
    def test_constant_fixed_controls(self):
        poor = compare_scenario(SCENARIOS["always_poor"])
        good = compare_scenario(SCENARIOS["always_good"])
        self.assertAlmostEqual(poor["fixed_0"]["summary"]["modeled_seconds"], 240)
        self.assertAlmostEqual(poor["fixed_2"]["summary"]["modeled_seconds"],
                               238 * 1.3 + 1.15 + 1)
        self.assertEqual(poor["fixed_2"]["summary"]["accepted_tokens"], 0)
        self.assertAlmostEqual(good["fixed_2"]["summary"]["modeled_seconds"], 104)
        self.assertEqual(good["fixed_2"]["summary"]["accepted_tokens"], 160)
        self.assertAlmostEqual(good["fixed_2"]["modeled_speedup_vs_k0"], 240 / 104)

    def test_cross_boundary_blocks_are_attributed_once(self):
        rows = compare_scenario((Phase(1, True), Phase(2, False)))
        first, second = rows["fixed_2"]["phases"]
        self.assertEqual(first["tokens_emitted_by_blocks_started"], 2)
        self.assertEqual(second["tokens_emitted_by_blocks_started"], 1)
        self.assertEqual(first["accepted"], 1)
        self.assertEqual(second["accepted"], 0)
        self.assertAlmostEqual(first["modeled_seconds"], 1.3)
        self.assertAlmostEqual(second["modeled_seconds"], 1)
        self.assertEqual(first["first_matching_normal_decision_delay_tokens"], 0)
        self.assertEqual(second["first_matching_normal_decision_delay_tokens"], 1)

    def test_zero_budget_equivalence_and_poor_to_good_recovery(self):
        rows = compare_scenario(SCENARIOS["poor_to_good"])
        self.assertEqual(rows["adaptive_0.0"], rows["adaptive_disabled"])
        self.assertIsNone(rows["adaptive_disabled"]["phases"][1]
                          ["first_matching_normal_decision_delay_tokens"])
        self.assertIsNotNone(rows["adaptive_unlimited"]["phases"][1]
                             ["first_matching_normal_decision_delay_tokens"])
        self.assertGreater(rows["adaptive_unlimited"]["summary"]["exploratory_blocks"], 0)

    def test_phase_accounting_and_determinism(self):
        for name, phases in SCENARIOS.items():
            with self.subTest(scenario=name):
                rows = compare_scenario(phases)
                self.assertEqual(rows, compare_scenario(phases))
                for label, row in rows.items():
                    with self.subTest(policy=label):
                        summary = row["summary"]
                        self.assertEqual(summary["emitted_tokens"], sum(p.length for p in phases))
                        self.assertEqual(sum(p["tokens_emitted_by_blocks_started"]
                                             for p in row["phases"]), summary["emitted_tokens"])
                        self.assertEqual(sum(p["blocks_started"] for p in row["phases"]),
                                         summary["verification_blocks"])
                        self.assertEqual(sum(p["accepted"] for p in row["phases"]),
                                         summary["accepted_tokens"])
                        self.assertEqual(sum(p["probes"] for p in row["phases"]),
                                         summary["exploratory_blocks"])
                        self.assertAlmostEqual(sum(p["modeled_seconds"] for p in row["phases"]),
                                               summary["modeled_seconds"])
                        for phase in row["phases"]:
                            delay = phase["first_matching_normal_decision_delay_tokens"]
                            if delay is not None:
                                self.assertTrue(0 <= delay < phase["end"] - phase["start"])

    def test_invalid_phases(self):
        for phases in ((), (Phase(0, True),), (Phase(True, False),), (Phase(2, 1),)):
            with self.subTest(phases=phases), self.assertRaises(ValueError):
                compare_scenario(phases)


if __name__ == "__main__":
    unittest.main()
