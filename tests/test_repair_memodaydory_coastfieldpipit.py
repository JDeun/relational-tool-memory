import unittest

import numpy as np
import rtm_repair_memodaydory_coastfieldpipit as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 305366001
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

    def test_initial(self):
        p = np.arange(1, 41, dtype=float).reshape(2, 10, 2)
        p /= p.sum()
        b = r.Conditional(p, [(0, 0, 0)] * 4, np.zeros(2), "memory")
        np.testing.assert_allclose(b.prior(), p, atol=1e-12)
        self.assertEqual(b.pre.size + b.w.size, 52)
