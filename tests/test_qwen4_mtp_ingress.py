import math
import unittest

from speculative.qwen4_mtp_ingress import ingress_reference, build_ingress_model


class IngressTests(unittest.TestCase):
    def setUp(self):
        self.token = [3., 4.]
        self.hidden = [[1., 0.], [0., 2.]]
        self.enorm = [2., 3.]
        self.hnorm = [[4., 5.], [6., 7.]]
        self.projection = [[1., 0., 1., 0.], [0., 1., 0., 1.]]
        self.epsilon = 0.5

    def evaluate(self, **changes):
        args = dict(token_embedding=self.token, hidden=self.hidden,
                    enorm=self.enorm, hnorm=self.hnorm, eh_proj=self.projection,
                    epsilon=self.epsilon)
        return ingress_reference(**(args | changes))

    def test_lanes_and_projection(self):
        out = self.evaluate()
        e0, e1 = 6 / math.sqrt(13), 12 / math.sqrt(13)
        self.assertAlmostEqual(out[0][0], e0 + 4)
        self.assertAlmostEqual(out[0][1], e1)
        self.assertAlmostEqual(out[1][0], e0)
        self.assertAlmostEqual(out[1][1], e1 + 14 / math.sqrt(2.5))

    def test_rejects_final_mixed_embedding(self):
        with self.assertRaises(ValueError):
            self.evaluate(hidden=[[1., 2.]])

    def test_rejects_invalid_data(self):
        for changes in (dict(epsilon=0), dict(epsilon=float("nan")),
                        dict(token_embedding=[float("inf"), 1.]),
                        dict(eh_proj=[[1., 2.], [3., 4.]]),
                        dict(hnorm=[[1., 2.], [3.]])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.evaluate(**changes)

    def test_zero_vectors(self):
        self.assertEqual(self.evaluate(token_embedding=[0., 0.],
                                       hidden=[[0., 0.], [0., 0.]]),
                         ((0., 0.), (0., 0.)))

    def test_openvino_cpu_matches_reference_if_available(self):
        try:
            import numpy as np
            import openvino as ov
        except ImportError:
            self.skipTest("OpenVINO CPU runtime is not installed")
        compiled = ov.Core().compile_model(
            build_ingress_model(self.enorm, self.hnorm, self.projection,
                                epsilon=self.epsilon), "CPU")
        result = compiled([np.array([self.token], np.float32),
                           np.array(self.hidden, np.float32)])[0]
        np.testing.assert_allclose(result, self.evaluate(), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
