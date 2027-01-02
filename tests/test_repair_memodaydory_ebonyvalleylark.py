import unittest

import numpy as np
import rtm_repair_memodaydory_ebonyvalleylark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 322766001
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

    def test_rank(self):
        y = np.array([0.3, 0.5, 0.2, 0.0])
        self.assertEqual(r.choose([0] * 5), 1.0)
        for b in r.POWERS:
            z = r.temper(y, b)
            self.assertEqual(z.argmax(), 1)
            self.assertAlmostEqual(z.sum(), 1.0)
