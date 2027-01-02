import unittest

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_morningcovewren as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 332366001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = r.r.train(first + 60000, coef, 1)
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
        self.assertEqual(len(z["detail"]["cert"]), 20)
        self.assertTrue(all(row[5] < 1e-10 for row in z["detail"]["cert"]))
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        x = np.arange(27, dtype=float).reshape(3, 9)
        w = np.exp(np.cos(x))
        w[:, 4] = 0
        for d in (np.sin(2 * x[0]), np.ones(9), np.arange(9) % 3 - 1):
            worst, chosen = own.minimum(w, d)
            self.assertAlmostEqual(worst, own.brute(w, d), places=12)
            u = w[chosen, np.arange(9)]
            self.assertAlmostEqual(worst, u @ d / u.sum(), places=12)
