import unittest

import numpy as np
import rtm_repair_memodaydory_northgroverail as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 302766001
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
        self.assertEqual(z["tv"][0][2], z["scores"]["fixed"][4])

    def test_fixed_bounds(self):
        p = np.zeros(10)
        p[1], p[8] = 0.35, 0.65
        v = np.stack((p, -p, p, -p))
        for name in ("memory", "mass", "sum"):
            np.testing.assert_allclose(r.Bank(name, v).load(), v, atol=1e-12)
