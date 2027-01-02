import unittest

import rtm_repair_memodaydory_olivecliffjay as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 320966001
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
        self.assertEqual(len(z["fractions"]), 20)
        self.assertTrue(all(0 <= x <= 1 for x in z["fractions"]))

    def test_feedback_stops(self):
        self.assertEqual(r.routes()["nofeed"][-1], 0.0)
        self.assertEqual(r.routes()["disable"][1], "late")
        self.assertEqual(r.routes()["half"][-1], 0.5)
