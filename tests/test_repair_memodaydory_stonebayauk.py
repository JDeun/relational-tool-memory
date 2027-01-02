import unittest

import numpy as np
import rtm_repair_memodaydory_stonebayauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 308366001
        coef = r.m.fit(first + 50000, 1)[1]

        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertLess(z["residual"], 1e-10)

    def test_cert(self):
        p = np.array([[0.3, 0.2, 0.0, 0.0], [0.28, 0.05, 0.1, 0.07]])
        self.assertTrue(r.common(p, 0.01))
        self.assertFalse(r.common(p, 0.10))
