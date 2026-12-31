import unittest

import rtm_repair_memodaydory_redwoodmeadowjay as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 304566001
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

    def test_interpretation(self):
        for v in [-1, 0, 1]:
            self.assertAlmostEqual(r.rate(0, v), r.rate(1, -v))
            self.assertAlmostEqual((r.rate(0, v) + r.rate(1, v)) / 2, 0.42)
