import unittest

import numpy as np
import rtm_repair_memodaydory_smokygull as a


class Boundary(unittest.TestCase):
    def test_support(self):
        s = np.zeros((1, 4, 3, 2))
        p = a.Plane(s, np.ones((1, 4, 3)))
        w = np.full((1, 16), 1 / 16)
        p.write(w)
        v = np.eye(96)[:1]
        y, u = p.update(v)
        np.testing.assert_array_equal(v, y)
        with self.assertRaises(ValueError):
            p.update(np.roll(v, 1), prev=u)
        z, _ = p.update(np.roll(v, 1), w, u)
        np.testing.assert_array_equal(z, np.roll(v, 1))
        with self.assertRaises(ValueError):
            p.update(np.zeros_like(v))
