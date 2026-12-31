import unittest

import numpy as np
import rtm_repair_memodaydory_grayheathwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 324366001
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

    def test_ridge(self):
        self.assertEqual(r.choose([0.0] * 5), 4)
        self.assertTrue(np.allclose(r.ridge(np.eye(8), np.ones((8, 2)), 1.0), 0.5))
