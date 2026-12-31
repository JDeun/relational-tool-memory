import unittest

import numpy as np
import rtm_repair_memodaydory_birchbayhawk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 308966001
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
        self.assertEqual(z["windows"]["on"]["n"], 4)

    def test_change(self):
        z = r.shift(308966001, 0)
        self.assertEqual(np.count_nonzero(np.diff(z)), 1)
