import unittest

import numpy as np
import rtm_repair_memodaydory_paleportdove as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 303166001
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

    def test_collapse(self):
        w = np.array([0.1, 0.2, -0.3, 0.4])
        c, h = 0.5, -0.8
        self.assertAlmostEqual(r.logit(w, c, h), r.BASE[3] + 0.1 + 0.6 * c - 0.7 * h)
