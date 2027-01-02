import unittest

import numpy as np
import rtm_repair_memodaydory_birchcoastchat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 324566001
        coef = r.a.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.a.q.u.KINDS[0],
            False,
            coef,
            r.a.damage(first, 0, r.a.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertLess(
            max(r.a.verify([[z]], models, r.routes(), r.forward).values()), 1e-10
        )

    def test_last(self):
        x = np.ones((20, 8))
        y = np.ones((20, 2))
        z = y.copy()
        v = r.split((x, y, z, None), 1.0)
        z[-1, 0] = 9.0
        self.assertTrue(np.array_equal(v, r.split((x, y, z, None), 1.0)))
