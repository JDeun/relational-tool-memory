import unittest

import numpy as np
import rtm_repair_memodaydory_meadownightwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 312766001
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
        self.assertEqual(z["epochs"]["change"]["n"], 4)

    def test_slices(self):
        labels = np.r_[np.zeros(7), np.ones(13)]
        self.assertEqual(r.cuts(0, 0, False, labels)["change"], slice(7, 11))
