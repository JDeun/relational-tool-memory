import unittest

import numpy as np
import rtm_repair_memodaydory_rednecklark as r


class Integrate(unittest.TestCase):
    def test_moments(self):
        p = r.m.prior(0.42)
        w, models = r.moments(np.zeros((3, 3), int), 0, 1)
        self.assertAlmostEqual(w, 0.5)
        for j, (e, s) in enumerate(models):
            np.testing.assert_allclose(e, 0.5)
            np.testing.assert_allclose(s[1], 1 / 4 if j in (0, 2) else 1 / 3)
            z = r.joint(p, 1, e, s)
            np.testing.assert_allclose(z.sum((0, 2)), np.tile(p, (3, 1)))
        self.assertEqual(len(r.trial(745)), 2)
