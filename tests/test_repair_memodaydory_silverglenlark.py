import unittest

import numpy as np
import rtm_repair_memodaydory_silverglenlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 304966001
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

    def test_signs(self):
        w = np.array([1.0, 0, 0, 0, 0, 0])
        p = np.ones((3, 2, 4)) * 0.125
        args = (w, 0.4, [1, -1], (0, 1, 0), p, True)
        self.assertEqual(r.choose(*args, 1), 1)
        self.assertEqual(r.choose(*args, -1), 0)
