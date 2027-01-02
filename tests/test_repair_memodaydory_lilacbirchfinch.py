import unittest

import rtm_repair_memodaydory_lilacbirchfinch as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 320766001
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
        self.assertEqual(z["later"]["n"], 19)
        self.assertLess(z["error"], 1e-10)

    def test_feedback_is_not_retention(self):
        a = r.routes()
        self.assertEqual(a["disable"], ("memory", "late", 0.5))
        self.assertEqual(a["nofeed"], ("memory", "memory", 0.0))
        self.assertEqual(a["neither"], ("memory", "late", 0.0))
