import unittest

import numpy as np
import rtm_repair_memodaydory_goldcliffchat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 309166001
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
        self.assertEqual(len(z["distance"]), 20)

    def test_projection(self):
        a, b, c, _ = np.eye(4)
        self.assertAlmostEqual(r.distance(0.2 * a + 0.8 * b, a, b), 0.0)
        self.assertAlmostEqual(r.distance(c, a, a), np.sqrt(2.0))
        self.assertAlmostEqual(r.distance(c, a, b), np.sqrt(1.5))
