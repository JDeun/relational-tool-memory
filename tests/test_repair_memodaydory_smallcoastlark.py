import unittest

import numpy as np
import rtm_repair_memodaydory_smallcoastlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 328966001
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

    def test_support(self):
        p = np.linspace(0.0, 1.0, 360).reshape(9, 2, 10, 2)
        p.flat[2] = 1e-100
        p /= p.sum()
        for n in (2, 3, 4):
            q = r.decode(r.encode(p, n))
            self.assertTrue(np.isfinite(r.width(p, q)))
            self.assertAlmostEqual(float(q.sum()), 1.0)
        self.assertFalse(r.accepted([0.5, 0.5, 0.0, 0.0], 0.0))
        self.assertTrue(r.accepted([0.8, 0.2, 0.0, 0.0], 0.3))
