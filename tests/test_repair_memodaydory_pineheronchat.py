import unittest

import numpy as np
import rtm_repair_memodaydory_pineheronchat as r
from rtm_repair_memodaydory_blueheathfinch import limits


class Check(unittest.TestCase):
    def test_service(self):
        first = 302166001
        coef = r.m.fit(first + 50000, 1)[1]
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["scores"]["fixed"], z["scores"]["dense_full"])

    def test_clip(self):
        a = np.full(10, 0.1)
        for d in (-0.16, 0.16):
            v = np.stack([a, 0.16 * a, d * a])
            lo, hi = limits(v)
            self.assertTrue(
                np.all(lo <= -0.68 * a + 1e-15) and np.all(hi >= 0.68 * a - 1e-15)
            )
