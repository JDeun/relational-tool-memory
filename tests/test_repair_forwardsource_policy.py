import unittest

import numpy as np
import rtm_repair_forwardsource_policy as p


class Ambiguity(unittest.TestCase):
    def test_unidentifiable(self):
        a, b = p.observed()
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
        self.assertAlmostEqual(a.sum(), 1)
        self.assertEqual(a.shape, (4, 2))
        self.assertAlmostEqual(a[0, 0] + a[1, 1], 0.75 * 0.635)

    def test_agreement(self):
        val = p.likelihood()
        choice = p.decide(val)
        self.assertEqual(choice[0], 0)
        self.assertEqual(choice[-1], 1)
        self.assertTrue((np.diff(choice) >= 0).all())
        np.testing.assert_array_equal(p.decide(np.ones((8, 2))), 0.5)

    def test_intervene(self):
        split = np.tile([False, False, True, True], (16, 1))
        obs = np.tile([1, 0], (16, 1))
        r = p.update(split, obs)
        np.testing.assert_array_equal(r[:, 0, :, 0], 0)
        np.testing.assert_array_equal(r[:, 2, :, 0], obs)
        np.testing.assert_array_equal(r[:, 0, :, 1], obs)
        obs[0, 1] = 2
        with self.assertRaises(ValueError):
            p.update(split, obs)
