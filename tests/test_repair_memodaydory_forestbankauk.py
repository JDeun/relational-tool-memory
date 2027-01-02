import unittest

import numpy as np
import rtm_repair_memodaydory_forestbankauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 306366001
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

    def test_margin(self):
        p = np.array([[0.28, 0.12, 0.03, 0.01], [0.23, 0.19, 0.13, 0.01]])
        self.assertTrue(r.common(p, 0.03))
        self.assertFalse(r.common(p, 0.04))
        self.assertFalse(r.common(p[:, ::-1] * np.array([[1.0], [0.0]]), 0))
