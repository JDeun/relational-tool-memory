import unittest

import numpy as np
import rtm_repair_glasspair_score as score


class ReadFailures(unittest.TestCase):
    def test_breakdown(self):
        d, u, z = score.src.prior.read.layer.rows(64).T
        a = np.column_stack([u, u * z])
        b = np.column_stack([d * 2, d * 2])
        x = np.stack([a + b, -a - b, a])
        parts = score.src.components(x)
        out = score.diagnose(np.stack([parts, parts]))
        np.testing.assert_array_equal(out["rescued"][:, 0], 512)
        np.testing.assert_array_equal(out["introduced"][:, 1], 512)
        np.testing.assert_array_equal(
            out["errors"][:, :, 0] - out["errors"][:, :, 1],
            out["rescued"] - out["introduced"],
        )
        with self.assertRaises(ValueError):
            score.diagnose(np.zeros((2, 3, 3, 12, 2)))

    def test_extra_control(self):
        pair = np.arange(128).reshape(64, 2) % 8
        rate = np.full((2, 2, 31, 64), 0.5)
        bits = np.full((*rate.shape, 2), 0.7)
        rate[:, :, 15] = 0.54
        bits[:, :, 15] = 0.9
        rate[:, :, 21] = 0.55
        rate[:, 0, 28] = 0.55
        out = score.screen(rate, bits, pair)
        self.assertTrue(out["transport"])
        np.testing.assert_array_equal(out["unique"], [False, True])
