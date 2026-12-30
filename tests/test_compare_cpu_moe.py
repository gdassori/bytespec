"""Matched policy comparison regressions with actual synthetic CPU tensors."""
import importlib.util
import unittest
from unittest.mock import patch

from speculative.compare_cpu_moe import BUDGET, DEPTHS, EOS, EVALUATION_SEEDS, compare_case
from speculative.exploration import ExplorationController
from speculative.moe_attention_cpu import MoEAttentionCache


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class MatchedMoETests(unittest.TestCase):
    def setUp(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_matched_policies_and_accounting(self):
        for seed in EVALUATION_SEEDS:
            for correlated in (True, False):
                with self.subTest(seed=seed, correlated=correlated):
                    self._check_case(compare_case(seed, correlated=correlated))

    def _check_case(self, case):
        rows = case["results"]
        self.assertEqual([r["policy"] for r in rows],
                         [f"fixed_{k}" for k in DEPTHS]
                         + ["adaptive_acceptance", "adaptive_expert"])
        baseline = rows[0]
        self.assertEqual(baseline["proposed"], 0)
        self.assertEqual(baseline["modeled_draft_bytes"], 0)
        self.assertEqual(baseline["blocks"], len(baseline["emitted"]))
        self.assertEqual(baseline["union_expert_bytes"],
                         baseline["unshared_expert_bytes"])
        self.assertEqual(baseline["ideal_pooled_expert_bytes"],
                         baseline["union_expert_bytes"])
        self.assertEqual(baseline["verification_passes"], baseline["blocks"])
        for row in rows:
            emitted = row["emitted"]
            self.assertEqual(emitted, baseline["emitted"])
            self.assertGreater(len(emitted), 0)
            self.assertLessEqual(len(emitted), BUDGET)
            self.assertNotIn(EOS, emitted[:-1])
            self.assertEqual(sum(row["depth_counts"].values()), row["blocks"])
            self.assertLessEqual(row["accepted"], row["proposed"])
            self.assertLessEqual(row["union_expert_bytes"],
                                 row["unshared_expert_bytes"])
            self.assertLessEqual(row["ideal_pooled_expert_bytes"],
                                 row["union_expert_bytes"])
            self.assertGreaterEqual(row["verification_passes"], row["blocks"])
            self.assertGreater(row["modeled_seconds"], 0)
            self.assertEqual(row["logical_expert_bytes_per_token"],
                             row["union_expert_bytes"] / len(emitted))
            prior = case["priors"][0]
            seconds = (row["blocks"] * prior["fixed_seconds"]
                       + row["modeled_draft_bytes"] / prior["draft_bytes_per_second"]
                       + row["union_expert_bytes"] / prior["expert_bytes_per_second"]
                       + row["modeled_other_bytes"] / prior["other_bytes_per_second"])
            self.assertAlmostEqual(row["modeled_seconds"], seconds, places=12)
            if row["policy"].startswith("fixed_"):
                depth = int(row["policy"].split("_")[1])
                self.assertTrue(all(k <= depth or not count
                                    for k, count in row["depth_counts"].items()))
                self.assertEqual(row["probes"], 0)

    def test_policy_costs_against_captured_routes(self):
        verify = MoEAttentionCache.verify_with_traffic
        observe = ExplorationController.observe
        savings = 0
        calibrated = 0
        for seed in EVALUATION_SEEDS:
            traces = {}
            observations = []

            def record_verify(cache, proposed, **kwargs):
                trace = verify(cache, proposed, **kwargs)
                traces.setdefault(cache, []).append(trace)
                return trace

            def record_observe(controller, **kwargs):
                trace = next(reversed(traces.values()))[-1]
                sizes = dict(trace.expert_sizes)
                cold = sum(sum(sizes[e] for e in {e for row in p.routes for e in row})
                           for p in trace.passes)
                expected = (cold if len(traces) == len(DEPTHS) + 2
                            and not trace.result.terminated else None)
                self.assertEqual(kwargs["observed_expert_bytes"], expected)
                observations.append(expected)
                return observe(controller, **kwargs)

            with (
                patch.object(MoEAttentionCache, "verify_with_traffic",
                             autospec=True, side_effect=record_verify),
                patch.object(ExplorationController, "observe",
                             autospec=True, side_effect=record_observe),
            ):
                case = compare_case(seed, correlated=False)
            self.assertEqual(len(traces), len(case["results"]))
            for row, blocks in zip(case["results"], traces.values()):
                cold = pooled = unshared = passes = 0
                for block in blocks:
                    sizes = dict(block.expert_sizes)
                    seen = set()
                    for p in block.passes:
                        selected = [e for routes in p.routes for e in routes]
                        cold += sum(sizes[e] for e in set(selected))
                        unshared += sum(sizes[e] for e in selected)
                        seen.update(selected)
                        passes += 1
                    pooled += sum(sizes[e] for e in seen)
                self.assertEqual(row["union_expert_bytes"], cold)
                self.assertEqual(row["ideal_pooled_expert_bytes"], pooled)
                self.assertEqual(row["unshared_expert_bytes"], unshared)
                self.assertEqual(row["verification_passes"], passes)
                savings += cold - pooled
            calibrated += sum(value is not None for value in observations)
        self.assertGreater(savings, 0)
        self.assertGreater(calibrated, 0)

    def test_repeatability(self):
        first = compare_case(202602, correlated=True)
        self.assertEqual(first, compare_case(202602, correlated=True))


if __name__ == "__main__":
    unittest.main()
