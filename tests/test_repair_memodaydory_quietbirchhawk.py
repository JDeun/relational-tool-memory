import unittest

import numpy as np
import rtm_repair_memodaydory_quietbirchhawk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 310166001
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
        self.assertEqual(len(z["checks"]), 5)
        for errors in z["checks"].values():
            self.assertLess(errors[0], 1e-10)
            self.assertLess(max(errors[1:]), 1e-6)

    def test_signs(self):
        self.assertTrue(np.isclose(r.MASS.sum(), 1.0))
        self.assertEqual(len(r.SEEDS), 8)
