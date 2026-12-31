"""Text-only controls for Qwen4 rotary phases."""
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from speculative.qwen4_text_rope import text_phase


SETTINGS = dict(context=1 << 20, base=10_000_000, sections=(11, 11, 10, 0))


@unittest.skipIf(np is None, "NumPy is required for phase tables")
class PhaseTests(unittest.TestCase):
    def test_origin_shape_and_small_position(self):
        origin = text_phase(0, **SETTINGS)
        self.assertEqual(origin.shape, (2, 32))
        self.assertEqual(origin.dtype, np.float32)
        np.testing.assert_array_equal(origin[0], np.ones(32))
        np.testing.assert_array_equal(origin[1], np.zeros(32))
        phase = text_phase(7, **SETTINGS)
        radians = 7 / (SETTINGS["base"] ** (np.arange(32) / 32))
        np.testing.assert_allclose(phase, [np.cos(radians), np.sin(radians)], atol=1e-6)

    def test_last_position_does_not_reset_at_section_edges(self):
        phase = text_phase(SETTINGS["context"] - 1, **SETTINGS)
        for i, value in ((0, "0x1.ffffep+19"), (1, "0x1.356642p+19"),
                         (10, "0x1.a9940cp+12"), (11, "0x1.012ceap+12"),
                         (21, "0x1.ab8862p+4"), (22, "0x1.025b44p+4"),
                         (31, "0x1.635e6cp-3")):
            theta = float.fromhex(value)
            np.testing.assert_allclose(phase[:, i], [math.cos(theta), math.sin(theta)],
                                       atol=1e-7, rtol=0)

    def test_reject_unsupported_settings(self):
        for position in (-1, True, 1.0, SETTINGS["context"]):
            with self.assertRaises(ValueError):
                text_phase(position, **SETTINGS)
        for overrides in (dict(base=1), dict(base=1 + 1e-12), dict(base=float("nan")),
                          dict(context=1 << 25), dict(sections=(11, 10, 11, 0)),
                          dict(sections=(11, 11, 10, False))):
            with self.assertRaises(ValueError):
                text_phase(2, **{**SETTINGS, **overrides})
