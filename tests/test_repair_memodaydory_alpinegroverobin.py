import unittest

import numpy as np
import rtm_repair_memodaydory_alpinegroverobin as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 303566001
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
        self.assertTrue(all(z["scores"]["memory"] == v for v in z["scores"].values()))

    def test_propagation(self):
        x = np.ones(10)
        self.assertEqual(r.propagate(x, x, 1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(r.propagate(x, x, 1.0, 0.0, 0.0, 0.5)[1], 0.08)
