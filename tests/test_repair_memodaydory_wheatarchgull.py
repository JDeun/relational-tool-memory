import unittest

import numpy as np
import rtm_repair_memodaydory_wheatarchgull as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 311166001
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
            r.development(first + 70000, coef, 1),
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(np.sum(z["bins"], 0)[0], 20)

    def test_margin(self):
        self.assertAlmostEqual(
            r.width(np.array([[0.3, 0.1, 0, 0], [0.05, 0.05, 0.2, 0.3]])), 0.3
        )
