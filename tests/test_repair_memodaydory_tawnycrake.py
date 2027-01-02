import unittest

import numpy as np
import rtm_repair_memodaydory_tawnycrake as t


class Actions(unittest.TestCase):
    def test_first_only(self):
        rng = np.random.default_rng(90999001)
        m, rho = t.train(rng)
        v, g, r = t.future(rng, t.f.links(rng), 6, 13)
        self.assertTrue((r.z == t.c.CANCEL).all())
        np.testing.assert_allclose(t.possible(m, r).sum(2), 1)
        self.assertTrue((t.choose(r, np.ones((13, 8))) // 2 != r.i // 2).all())
        t.verify(m, t.f.kernel(rho), t.h.START, v, g, r)

    def test_no_action(self):
        a = np.full((1, 8, 3, 81), 1 / 243)
        np.testing.assert_allclose(t.mi(a), 0.0, atol=1e-14)
