import unittest

import numpy as np
import rtm_repair_forwardrisk_policy as p


class Policy(unittest.TestCase):
    def test_env(self):
        e = p.calibrate()
        self.assertEqual(e.shape, (36, 3))
        np.testing.assert_array_equal(e[:12], p.prior.environments())
        np.testing.assert_array_equal(e[12:24, 1], 0)
        np.testing.assert_allclose(e[24:, 1], 2 * e[:12, 1])

    def test_synthetic(self):
        env = np.tile([0.65, 0.0, 0.15], (12, 1))
        x, y, c, a, b = p.optimize(env)
        self.assertAlmostEqual(x @ c, 0)
        self.assertAlmostEqual(y @ b, 0)
        self.assertTrue((a @ x <= b).all())
