import unittest

import numpy as np
import rtm_repair_memodaydory_plumridgehawk as r


class Total(unittest.TestCase):
    def test_restore(self):
        for c in (-1.0, 0.0, 1.0):
            s = np.r_[np.full(10, 0.1), np.zeros(20), c]
            v = r.restore_total(s)
            self.assertAlmostEqual(v[3].sum(), c)
            self.assertGreaterEqual(r.invert(v).min(), -1e-12)

    def test_live(self):
        seed = 301366001
        z = r.run(
            seed, 3, "return", True, r.m.fit(seed + 50000, 1)[1], r.damage(seed, 3, 3)
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertLess(z["maxgap"][0], 1e-10)
