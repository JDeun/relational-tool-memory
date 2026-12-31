import unittest

import numpy as np
import rtm_repair_memodaydory_stillwoodfinch as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 310366001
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

    def test_controls(self):
        w = np.zeros(7)
        self.assertEqual(r.controls("memory", w, r.MASS, r.MASS, 0.5), (0.5, 0.125))
        self.assertEqual(r.controls("nokeep", w, r.MASS, r.MASS, 0.5), (1.0, 0.125))
