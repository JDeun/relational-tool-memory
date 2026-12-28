import unittest

import numpy as np
import rtm_repair_memodaydory_russetfalcon as r


class Learn(unittest.TestCase):
    def test_counts(self):
        p = np.array([0.35, 0.25, 0.4, -0.25, 0.3, 0.75, 0.5])
        z = r.joint(p)
        np.testing.assert_allclose(z.sum((0, 2)), p[:3])
        np.testing.assert_allclose(z.sum((0, 1)), [0.625, 0.375])

    def test_physical(self):
        x = r.m.PHYSICAL[[0, 1, 2, 2]]
        p = r.moments(x)
        self.assertEqual(int(np.argmax(p[:3])), 2)
        self.assertGreater(p[3], 0.9)

    def test_target(self):
        a = np.array([[0.4, 0.3, 0.3]])
        self.assertEqual(r.choose(a, True).sum(), 1)
        self.assertFalse(r.choose(a, False).any())
