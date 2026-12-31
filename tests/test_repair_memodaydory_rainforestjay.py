import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_rainforestjay as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 334366001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = own.f.e.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        z = own.run(*args, allow=lambda t, _: t == 19)
        self.assertIsNone(z["later"])
        for tag in own.TAGS:
            d = z["detail"][tag]
            self.assertEqual(np.shape(d["tv"]), (4, 4))
            self.assertEqual(d["first"]["n"], 4)
            self.assertEqual(d["rest"]["n"], 12)
            self.assertEqual(d["full"]["n"], 16)
        errors = r.model.verify([[z]], models, own.f.PATHS, own.f.e.forward)
        self.assertLess(max(errors.values()), 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        self.assertEqual(
            [j for k in own.STOPS for j in range(k, k + 4)], list(range(4, 20))
        )
        self.assertEqual(own.KEYS, ("memory", "current", "bare", "last"))
