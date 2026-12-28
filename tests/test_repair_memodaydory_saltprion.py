import unittest

import numpy as np
import rtm_repair_memodaydory_saltprion as f


class Utility(unittest.TestCase):
    def test_counter(self):
        t = np.array([[-0.5], [-0.5], [0.5]])
        v, cap = f.benefit(t, np.array([0.5, 0.3, 0.2]), np.eye(3))
        np.testing.assert_allclose(v, [0, 0, 0.2], atol=1e-14)
        self.assertAlmostEqual(cap, 0.2)

    def test_exact(self):
        self.assertLess(f.trial(85599001)["error"], 1.0e-11)
