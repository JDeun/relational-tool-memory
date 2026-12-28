import unittest

import numpy as np
import rtm_repair_memodaydory_orchardfinch as r


class Target(unittest.TestCase):
    def test_mask(self):
        rng = np.random.default_rng(80399001)
        t = rng.random((4, 9, 9, 22))
        q = np.zeros((4, 4), int)
        v = r.aware(t, q)
        t[:, :, :, 1:12:3] = 0.0
        t[:, :, :, 2:12:3] = 0.0
        np.testing.assert_allclose(v, r.aware(t, q))

    def test_same(self):
        rng = np.random.default_rng(80399002)
        g = r.e.grid(rng.random((7, 9, 9, 22)))
        p = r.e.choose(g, True)
        np.testing.assert_array_equal(p.branches, r.second(g, p.first).branches)
