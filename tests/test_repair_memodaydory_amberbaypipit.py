import unittest

import rtm_repair_memodaydory_amberbaypipit as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 328766001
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
        self.assertEqual(len(z["movement"]), 3)

    def test_fixed(self):
        for t in r.TURN:
            self.assertEqual(
                [r.active(i) for i in range(t - 1, t + 3)], [0.0, 0.0, 1.0, 1.0]
            )
