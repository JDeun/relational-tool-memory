import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_violetcoasttern as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 338566001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = own.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        z = own.run(*args, allow=lambda t, _: t == 5)
        self.assertTrue(all(0 < t < 1 for t in z["gain"]))
        self.assertEqual(z["scores"]["disable"][:3], z["scores"]["newcalc"][:3])
        errors = r.model.verify([[z]], models, own.PATHS, own.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        x = np.full((9, 2, 2), 1 / 36)
        y = np.full((2, 2, 10), 0.1)
        self.assertEqual(own.feature(x, y, "rel"), 0.0)
        y[1, 1, 1] += 0.05
        y[1, 1, 0] -= 0.05
        self.assertAlmostEqual(own.feature(x, y, "rel"), 0.0025)
        self.assertAlmostEqual(own.feature(x, y, "mass"), 1 / 36)
