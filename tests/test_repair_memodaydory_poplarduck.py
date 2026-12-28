import unittest

import numpy as np
import rtm_repair_memodaydory_poplarduck as k


class Moments(unittest.TestCase):
    def test_prior(self):
        self.assertAlmostEqual(k.PRIOR.sum(), 1.0)
        self.assertAlmostEqual(4 * k.PRIOR[2:] @ (k.LEVEL**2), 1 / 3)

    def test_projection(self):
        t = np.array([0.0, 0.5, 1.0])
        np.testing.assert_allclose(k.basis(t), np.eye(5))
        np.testing.assert_allclose(k.basis(k.LEVEL)[2:, 2:] @ (t**2), k.LEVEL**2)
