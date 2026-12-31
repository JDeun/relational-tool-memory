import unittest

import numpy as np
import rtm_repair_memodaydory_emberbirchchat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 310766001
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
        self.assertEqual(z["epochs"]["change"]["n"], 4)

    def test_recovery(self):
        for k in range(8):
            s = r.cuts(310766001, k, True, np.zeros(20))["recover"]
            self.assertEqual(len(np.arange(20)[s]), 3)
