"""Sensitivity aggregation and real synthetic CPU policy controls."""
import importlib.util
import unittest
from unittest.mock import patch

from speculative.cost_sensitivity import scenario, summarize_cases
from speculative.compare_cpu_moe import compare_case


def case(seed, tokens, baseline, alternative):
    return {"seed": seed, "correlated_drafter": True, "results": [
        {"policy": "fixed_0", "emitted": list(range(tokens)), "modeled_seconds": baseline},
        {"policy": "fixed_1", "emitted": list(range(tokens)), "modeled_seconds": alternative},
    ]}


class SensitivityAccountingTests(unittest.TestCase):
    def test_weighted_aggregation_and_outcomes(self):
        results = summarize_cases([case(1, 1, 2, 1), case(2, 9, 18, 19),
                                   case(3, 10, 20, 20)])
        row = results["fixed_1"]
        self.assertEqual(row["tokens"], 20)
        self.assertEqual(row["modeled_seconds_per_token"], 2)
        self.assertEqual(row["modeled_speedup_vs_baseline"], 1)
        self.assertEqual([row[k] for k in ("wins", "ties", "losses")], [1, 1, 1])

    def test_invalid_cases(self):
        for inputs in ([], [case(1, 1, 2, 1)] * 2,
                       [case(1, 1, 2, 0)], [case(1, 1, 2, float("nan"))]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                summarize_cases(inputs)
        bad = case(1, 2, 2, 1)
        bad["results"][1]["emitted"] = [9, 8]
        with self.assertRaises(ValueError):
            summarize_cases([bad])

    def test_scenario_reexecutes_both_drafters_with_scaled_costs(self):
        with patch("speculative.cost_sensitivity.compare_case") as compare:
            compare.side_effect = lambda seed, **kw: {
                **case(seed, 1, 2, 1), "correlated_drafter": kw["correlated"]}
            result = scenario(4, 100, seeds=(7, 8))
        self.assertEqual(result["case_count"], 4)
        self.assertEqual(compare.call_count, 4)
        for call in compare.call_args_list:
            self.assertEqual(call.kwargs["draft_rate_scale"], 4)
            self.assertEqual(call.kwargs["fixed_time_scale"], 100)
        self.assertEqual(result["policies"]["fixed_1"]["wins"], 4)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class SensitivityNumericTests(unittest.TestCase):
    def test_scaled_priors_and_serial_costs(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        original = compare_case(202601, correlated=True)
        self.assertEqual(original, compare_case(202601, correlated=True,
                                               draft_rate_scale=1, fixed_time_scale=1))
        scaled = compare_case(202601, correlated=True,
                              draft_rate_scale=4, fixed_time_scale=100)
        prior = scaled["priors"][0]
        self.assertEqual(prior["draft_bytes_per_second"], 4e9)
        self.assertAlmostEqual(prior["fixed_seconds"], 1e-4)
        for row in scaled["results"]:
            self.assertEqual(row["emitted"], original["results"][0]["emitted"])
            cost = (row["blocks"] * prior["fixed_seconds"]
                    + row["modeled_draft_bytes"] / prior["draft_bytes_per_second"]
                    + row["union_expert_bytes"] / prior["expert_bytes_per_second"]
                    + row["modeled_other_bytes"] / prior["other_bytes_per_second"])
            self.assertAlmostEqual(row["modeled_seconds"], cost, places=12)
        # Fixed policies have the same decisions; adaptive policies can change.
        for left, right in zip(original["results"][:5], scaled["results"][:5]):
            self.assertEqual(left["depth_counts"], right["depth_counts"])
        self.assertNotEqual(original["results"][-1]["depth_counts"],
                            scaled["results"][-1]["depth_counts"])
        for scale in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                compare_case(202601, correlated=True, draft_rate_scale=scale)


if __name__ == "__main__":
    unittest.main()
