import unittest

import numpy as np
import rtm_repair_memodaydory_birchsealfinch as c


class Coupling(unittest.TestCase):
    def test_product(self):
        rng = np.random.default_rng(262566001)
        s = rng.dirichlet(np.ones(36)).reshape(3, 3, 2, 2)
        p = c.product(s)
        np.testing.assert_allclose(p.sum(-1), s.sum(-1))
        np.testing.assert_allclose(c.u.mode(p), c.u.mode(s))
        self.assertTrue(c.overlap(np.vstack([np.eye(4), np.eye(4)[::-1]])))
        self.assertFalse(c.overlap(np.eye(8)))

    def test_direction(self):
        x = np.zeros_like(c.u.start())
        x[1, 0] = np.array([[19, 1], [11, 9]]) / 40
        for st, expect in [(x, [0.692, 0.612]), (c.product(x), [0.54, 0.54])]:
            values = [c.u.mode(c.u.step(st, np.ones(2), [j])).max() for j in range(2)]
            np.testing.assert_allclose(values, expect)
