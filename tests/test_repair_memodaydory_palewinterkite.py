import unittest

import numpy as np
import rtm_repair_memodaydory_palewinterkite as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 309566001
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
        self.assertEqual(len(z["localspread"]), 20)

    def test_local(self):
        v = np.zeros((9, 2, 10))
        v[0, 0, 0] = 1.0
        w = np.zeros(7)
        w[4] = 1.0
        k = r.local(v, v, w)
        self.assertEqual(k[0, 1], 0.5)
        self.assertAlmostEqual(k[0, 0], 1 / (1 + np.exp(-1)))
