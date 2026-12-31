import unittest

import rtm_repair_memodaydory_olivecliffskua as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 328566001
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

    def test_threshold(self):
        for x in (-0.2, 0.0, 0.2):
            self.assertEqual(r.sparse(x), 0.0)
        self.assertLess(r.sparse(-0.21), 0.0)
        self.assertEqual(r.sparse(0.7), -r.sparse(-0.7))
