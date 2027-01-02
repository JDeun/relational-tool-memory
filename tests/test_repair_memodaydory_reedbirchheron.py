import unittest

import numpy as np
import rtm_repair_memodaydory_reedbirchheron as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 311566001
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
        self.assertEqual(z["usage"]["single"][2], 2 * z["usage"]["single"][0])

    def test_symmetry(self):
        class Model:
            fade, scale, lag, last = 0.2, 0.2, 0.0, [-1, 1]

        p = np.full((9, 2, 10, 2), 1 / 360)
        u = np.full((2, 10, 2), 0.3)
        w = {"signs": [1, -1], "channels": [u] * 3}
        self.assertAlmostEqual(r.future(p, u, Model, 1, w), r.future(p, u, Model, 0, w))
