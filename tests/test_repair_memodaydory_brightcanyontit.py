import unittest

import numpy as np
import rtm_repair_memodaydory_brightcanyontit as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 313366001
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
        self.assertLess(z["numeric"][1], 1e-6)
        self.assertLess(z["hidden"][0][0], 1e-10)

    def test_zero_relation(self):
        w = 0.2 * np.sin(np.arange(47))
        p = np.full((2, 10, 2), 1 / 40)
        b = r.Signed(p, [(None, None, 1)] * 4, w)
        self.assertEqual(b.h.shape, (4,))
        np.testing.assert_allclose(b.distribution(), r.MASS[:, None, None, None] * p)
