import unittest

import numpy as np
import rtm_repair_memodaydory_alderpineauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 320166001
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
        self.assertEqual([len(v) for v in z["bounds"].values()], [15, 11, 7])
        self.assertEqual(z["later"]["n"], 19)

    def test_box(self):
        cond = np.array([[0.8, 0.2, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]])
        mass = np.array([0.5, 0.5])
        z = np.zeros(2)
        self.assertGreater(r.margin(cond, mass, 1, z, z), 0)
        self.assertLess(r.margin(cond, mass, 1, z - 1, z + 1), 0)
        equal = np.full((2, 4), 0.25)
        self.assertLess(r.margin(equal, mass, 1, z, z), 0)
