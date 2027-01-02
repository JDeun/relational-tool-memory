import unittest

import numpy as np
import rtm_repair_memodaydory_snowcanyonwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 308166001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(z["early"]["n"], 3)

    def test_bound(self):
        p = np.zeros((9, 2, 10, 2))
        p[0, 0, 0, 0] = 0.75
        p[1, 0, 0, 1] = 0.25
        c, d, e = r.project(p)
        self.assertAlmostEqual(e, 1 / 3)
        np.testing.assert_allclose((c - e * d).sum(0), p.sum(0))
        self.assertGreaterEqual((c - e * d).min(), -1e-12)
