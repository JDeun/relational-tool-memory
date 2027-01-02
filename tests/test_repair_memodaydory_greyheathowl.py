import unittest

import numpy as np
import rtm_repair_memodaydory_greyheathowl as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 302966001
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

    def test_weights(self):
        l = np.array([1.0, 0.2])
        a = np.array([0.9, 0.1])
        b = a[::-1]
        self.assertEqual(r.weight(0.0), 0.25)
        self.assertLess(r.weight(r.adjust(0.0, a, b, l)), 0.25)
        self.assertGreater(r.weight(r.adjust(0.0, b, a, l)), 0.25)
