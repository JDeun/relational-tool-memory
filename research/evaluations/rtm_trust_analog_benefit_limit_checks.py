"""R1858. Verify that choosing the label precedes scenario averaging."""

import unittest

import numpy as np
import rtm_trust_analog_benefit_limit as bound


class Limit(unittest.TestCase):
    def test_common_label(self):
        m = np.full((2, 8, 7), 0.5)
        a = np.full_like(m, 0.75)
        a[:, 0] = 0.25
        take = np.zeros_like(a, dtype=bool)
        take[:, 0] = True
        r = bound.bounds(m, a, take, np.ones((1, 7)))
        for k in ("any", "anyBestLabel", "selectedBestLabel"):
            np.testing.assert_allclose(r[k], 0.09375, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(r["selected"], np.zeros((1, 7)))
        self.assertLess(r["anyBestLabel"].max(), 0.1875)
