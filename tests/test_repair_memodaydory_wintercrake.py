import unittest

import numpy as np
import rtm_repair_memodaydory_wintercrake as a


class Integration(unittest.TestCase):
    def test_shared(self):
        rng = np.random.default_rng(89999001)
        m, _ = a.f.train(rng)
        tab = a.k.table(a.k.anchors(m), a.k.design(rng, m))
        sys = a.system(m, tab, False)
        u = a.path(sys, np.full((24, 6), 3), "cycle")[0][1]
        first = a.p.h.maps(m)[0][0, 0].prod()
        self.assertAlmostEqual(u[:2].sum(), 0.75 * first / (0.75 * first + 0.25 / 3))

    def test_stop(self):
        q = [(i, None, 0.1) for i in range(24)]
        self.assertEqual(a.stop(q), q[10])
