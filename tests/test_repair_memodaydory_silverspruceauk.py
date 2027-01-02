import unittest

import numpy as np
import rtm_repair_memodaydory_silverspruceauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 312566001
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
        self.assertLess(z["weighted"][0], 1e-10)

    def test_center(self):
        w = np.array([0.3, 0.7])
        r = np.array([0.8, 0.1])
        diff = r - w @ r
        self.assertAlmostEqual(w @ diff, 0.0)
        self.assertGreater(w @ (diff * np.array([1.0, -1.0])), 0.0)
