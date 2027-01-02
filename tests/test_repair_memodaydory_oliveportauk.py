import unittest

import numpy as np
import rtm_repair_memodaydory_oliveportauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 324966001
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
        self.assertEqual(z["scores"]["identity"], z["scores"]["doff"])
        self.assertLess(
            max(r.a.verify([[z]], models, r.routes(), r.forward).values()), 1e-10
        )

    def test_off(self):
        w = np.ones(80)
        u = r.a.signed(w, 0.0)
        self.assertTrue(np.all(u[48:72] == 0))
        self.assertTrue(np.array_equal(w[:48], u[:48]))
