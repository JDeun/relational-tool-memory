"""Check both scaling directions against a dense grid and constant shifts."""

import unittest

import numpy as np
import rtm_internal_scale_bound as scale


class ScaleBound(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(97901)
        joint = rng.dirichlet(np.ones(6), size=32).reshape(32, 3, 2)
        y = rng.integers(2, size=32)
        s = 0.4 * rng.normal(size=(32, 3))
        result = scale.bound(joint, s, y)
        for k, side in (("attenuate", 1), ("reverse", -1)):
            alpha = np.linspace(0, side, 10001)[:, None, None]
            pred = scale.direct.forecast(joint[None], alpha * s)
            dense = result["removedBrier"] - np.min(((y - pred) ** 2).mean(-1))
            self.assertLessEqual(dense, result[k]["upper"])
            self.assertAlmostEqual(dense, result[k]["best"], places=6)
            shifted = scale.bound(joint, s + 5, y)
            self.assertAlmostEqual(shifted[k]["best"], result[k]["best"], places=12)

    def test_no_contrast(self):
        result = scale.bound(
            np.ones((3, 3, 2)) / 6, np.ones((3, 3)), np.array([1, 1, 0])
        )
        self.assertEqual(result["curvature"], 0.0)
        self.assertTrue(result["attenuate"]["belowMargin"])
