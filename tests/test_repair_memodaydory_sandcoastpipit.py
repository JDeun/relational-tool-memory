import unittest

import numpy as np
import rtm_repair_memodaydory_sandcoastpipit as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 302366001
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
        self.assertEqual(sum(z["refresh"]) - z["refresh"][2], 20)

    def test_boundary(self):
        self.assertTrue(r.sure(np.array([0.3, 0.3]), 0.0))
        self.assertFalse(r.sure(np.array([0.3, 0.31]), 0.01))
        self.assertTrue(r.sure(np.array([0.3, 0.32]), 0.01))
