import unittest

import numpy as np
import rtm_repair_memodaydory_lilacbayhawk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 324166001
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

    def test_denominators(self):
        z = r.average(np.ones((40, 2)), 2)
        self.assertTrue(np.allclose(z[:-6], 0.25))
        self.assertTrue(np.allclose(z[-6:, 1], [1 / 3, 1 / 3, 0.5, 0.5, 1.0, 1.0]))
