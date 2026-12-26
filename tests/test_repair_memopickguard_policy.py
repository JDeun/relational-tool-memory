import unittest

import numpy as np
import rtm_repair_memopickguard_policy as p


class TestGuard(unittest.TestCase):
    def test_limit(self):
        x = {
            "older": np.ones((2, 64, 2, 2, 2, 2, 5, 4)),
            "strength": np.zeros((64, 2, 2, 2, 2)),
        }
        x["strength"][0, ..., 0] = 1
        x["strength"][1, ..., 1] = 1
        y = p.policy(x, p.prior.prior.scores())["older"]
        np.testing.assert_array_equal(y[:, 2:], 0)
        np.testing.assert_array_equal(y[:, 1, ..., [0, 3]], 0)
        # Recent-only and pooled estimates may drop below .5.
        self.assertGreater(y[:, 1, ..., 1:3].min(), 0)
        np.testing.assert_allclose(y[0, ..., 1], y[1, ..., 1], rtol=0, atol=1e-12)
        self.assertTrue((y[:, 0, ..., 3] < y[:, 0, ..., 0]).any())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.policy({"strength": np.ones(3)}, p.prior.prior.scores())
