import math
import unittest

from speculative.qwen4_mtp_hc import (
    combine_reference, mix_reference, split_down_inject,
)


class HyperConnectionTests(unittest.TestCase):
    def test_mixing_and_injection(self):
        # d=2, hc=2, rank=1: normalized lanes are exactly [(1, 0), (0, 2)].
        residual = [[1., 0.], [0., 1.]]
        norm = [[1., 3.], [4., 2.]]
        down = [[2., 0., 0., -2.]]
        up = [[1.], [2.], [3.], [-1.]]
        inject = [[2., 0., 0., 0.], [0., 0., 0., -1.]]
        mixed, raw = mix_reference(residual, norm, down, up, epsilon=0.5,
                                   inject=inject)
        low = -1 / (1 + math.e)
        self.assertAlmostEqual(mixed[0], 0.5 / (1 + math.exp(-low)))
        self.assertAlmostEqual(mixed[1], 1 / (1 + math.exp(low)))
        self.assertEqual(raw, (1., -1.))
        self.assertEqual(mix_reference(residual, norm, down, up, epsilon=0.5),
                         (mixed, None))

    def test_scatter_zero_and_asymmetric(self):
        residual = [[1., 2.], [3., 4.]]
        self.assertEqual(combine_reference(residual, [2., -1.], [0., 0.]),
                         ((3., 1.), (5., 3.)))
        actual = combine_reference(residual, [2., -1.], [math.log(3), -math.log(3)])
        self.assertEqual(actual, ((4., 0.5), (4., 3.5)))

    def test_merged_weight_order(self):
        self.assertEqual(split_down_inject([[1, 2], [3, 4], [5, 6]], rank=1, hc=2),
                         (((1., 2.),), ((3., 4.), (5., 6.))))
        with self.assertRaises(ValueError):
            split_down_inject([[1, 2]], rank=1, hc=2)

    def test_invalid_geometry(self):
        for bad in ([], [[1.]], [[1., float("inf")]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mix_reference([[1., 2.]], [[1., 1.]], bad, [[1.], [2.]],
                              epsilon=0.5)
        with self.assertRaises(ValueError):
            combine_reference([[1., 2.]], [1., 2.], [0., 1.])


if __name__ == "__main__":
    unittest.main()
