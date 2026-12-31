import unittest

import numpy as np
import rtm_repair_memodaydory_bluemoorhawk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 304366001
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
        self.assertEqual(z["tests"][0] - z["tests"][1], z["precision"][0][0])

    def test_uniform_mass_cancellation(self):
        v = np.zeros((3, 10))
        v[0] = 1.0
        self.assertEqual(r.bound(v, 0.5, 1.0), 0.0)
        v[1, 3] = 0.125
        self.assertEqual(r.bound(v, 0.5, 0.5), 0.0625)
