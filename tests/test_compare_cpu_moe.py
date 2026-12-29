"""Matched policy comparison regressions with actual synthetic CPU tensors."""
import importlib.util
import unittest

from speculative.compare_cpu_moe import BUDGET, DEPTHS, EOS, compare_case


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class MatchedMoETests(unittest.TestCase):
    def setUp(self):
        import torch

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_matched_policies_and_accounting(self):
        for correlated in (True, False):
            with self.subTest(correlated=correlated):
                case = compare_case(202601, correlated=correlated)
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

    def test_repeatability(self):
        first = compare_case(202602, correlated=True)
        self.assertEqual(first, compare_case(202602, correlated=True))


if __name__ == "__main__":
    unittest.main()
