import unittest

import numpy as np
import rtm_repair_memodaydory_cedarhavengull as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 323366001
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
        self.assertEqual(len(z["gains"]), 20)

    def test_gain(self):
        y = np.eye(4)
        q = np.full((4, 4), 0.25)
        d = 0.5 * (y - q)
        self.assertTrue(
            np.allclose(
                ((2 * (y - q) - d) * d).sum(1), ((y - q) ** 2 - (y - q - d) ** 2).sum(1)
            )
        )
