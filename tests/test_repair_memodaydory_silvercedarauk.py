import unittest

import numpy as np
import rtm_repair_memodaydory_silvercedarauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 321366001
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
        self.assertEqual(z["scores"]["randrev"][3], 0)
        self.assertEqual(z["scores"]["reverse"][3], 0)

    def test_sign(self):
        w = np.arange(80.0)
        np.testing.assert_array_equal(r.flip(r.flip(w)), w)
        np.testing.assert_array_equal(r.flip(w)[48:72], -w[48:72])
        np.testing.assert_array_equal(r.flip(w)[72:], w[72:])
