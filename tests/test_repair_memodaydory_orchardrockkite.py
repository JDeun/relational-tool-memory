import unittest

import numpy as np
import rtm_repair_memodaydory_orchardrockkite as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 304766001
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

    def test_sign(self):
        np.testing.assert_allclose(r.rates(np.zeros(2)), [0.4, 0.25])
        self.assertLess(r.rates(np.array([12.0, 2.0]))[0] + 0.16, 1.0)
