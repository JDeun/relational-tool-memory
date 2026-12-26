import unittest

import numpy as np
import rtm_repair_memopriority_score as s
from test_repair_memopriority_policy import example


class PriorityTest(unittest.TestCase):
    def test_ties(self):
        z = s.p.actions(*example())
        for k in ("weighted", "alone", "joint"):
            z[k].fill(0)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["expected"], 0.5)
        np.testing.assert_array_equal(y["adjusted"], 1)
        self.assertFalse(y["passed"].any())

    def test_clean(self):
        z = s.p.actions(*example())
        z["past"][:] = 1
        z["alone"][:] = np.array([1, -1])
        z["weighted"][..., 0, :, :] = np.array([1, -1])[:, None]
        z["weighted"][..., 1, :, :] = np.array([-1, 1])[:, None]
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["movement"], 1)
        for k in (2, 6):
            np.testing.assert_allclose(y["expected"][:, :, 0, :, k], 1)
            np.testing.assert_allclose(y["expected"][:, :, 1, :, k], 0.9)
            self.assertAlmostEqual(y["expected"][0, 0, 2, 0, k], 0.925)
        np.testing.assert_allclose(
            y["means"][..., 1] + y["means"][..., 2],
            y["means"][..., 0] + y["means"][..., 3],
        )
        self.assertAlmostEqual(y["expected"][0, 0, 2, 0, 4], 0.65)

    def test_inconsistent(self):
        z = s.p.actions(*example())
        z["past"][0] = 0.5
        z["past"][1] = 0
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_flips(self):
        total = np.zeros((2, 8, 32, 8, 3, 7), np.int64)
        total[:, 0, ..., 0] = 5 * s.DEN
        y = s.contrasts(total)
        np.testing.assert_array_equal(y["p"], 2 / 65536)
        self.assertTrue(y["passed"].all())
        total[:, 0, ..., 0, 2] = 5 * s.DEN
        total[:, 0, ..., 0, 0] = 0
        y = s.contrasts(total)
        self.assertFalse(y["passed"][:, 1].any())
