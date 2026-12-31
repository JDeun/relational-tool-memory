import unittest

import numpy as np
import rtm_repair_memodaydory_sandlakehawk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 328166001
        coef = r.a.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.a.q.u.KINDS[0],
            False,
            coef,
            r.a.damage(first, 0, r.a.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertLess(
            max(r.a.verify([[z]], models, r.routes(), r.forward).values()), 1e-10
        )
        self.assertEqual(len(z["forced"]), 6)

    def test_factor(self):
        for d in r.GAPS:
            v = np.ones((9, 1))
            np.testing.assert_equal(r.restore(v, d, "fade"), v / 2**d)
            np.testing.assert_equal(r.restore(v, d, "flip"), -v)
