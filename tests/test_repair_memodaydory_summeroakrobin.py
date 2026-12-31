import unittest

import rtm_repair_memodaydory_summeroakrobin as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 326566001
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

    def test_hold(self):
        for a in [True, False]:
            self.assertEqual(
                r.strength("agree", 3, a) + r.strength("conflict", 3, a), 1.0
            )
            self.assertEqual(r.strength("fade", 3, a), 0.125)
