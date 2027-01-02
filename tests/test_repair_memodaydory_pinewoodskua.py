import unittest

import rtm_repair_memodaydory_pinewoodskua as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 326166001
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
        self.assertEqual(len(z["reuse"]["memory"][0]), 20)

    def test_position(self):
        self.assertEqual(r.base.classify_gains([0, 1, 0, 0, -1])[-1], "reused")
