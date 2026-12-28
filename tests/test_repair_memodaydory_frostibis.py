import unittest

import numpy as np
import rtm_repair_memodaydory_frostibis as f


class Factors(unittest.TestCase):
    def test_zero(self):
        x = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 2.0], [3.0, 1.0, 0.0]])
        p = np.array([0.2, 0.5, 0.3])
        np.testing.assert_allclose(f.mixed(p, x), f.core.norm(f.ref.slow(p, x)))
        self.assertAlmostEqual(f.joint(p, x), f.ref.joint(p, x))
        with self.assertRaises(ValueError):
            f.mixed(p, np.zeros_like(x))

    def test_single(self):
        p = np.array([0.25, 0.75])
        np.testing.assert_allclose(f.mixed(p, np.array([[4.0, 0.2]]))[0], p)
