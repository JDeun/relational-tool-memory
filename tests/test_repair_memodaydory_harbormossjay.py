import unittest

import numpy as np
import rtm_repair_memodaydory_harbormossjay as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 310566001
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
        self.assertLess(z["alignment"], 1e-10)

    def test_independent(self):
        w = np.zeros(7)
        self.assertEqual(r.controls("memory", w, r.MASS, r.MASS, 0.5), (0.5, 0.25))
        w[3] = 1.0
        a, b = r.controls("memory", w, r.MASS, r.MASS, 0.75)
        self.assertEqual(a, 0.5)
        self.assertGreater(b, 0.25)
