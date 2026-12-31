import unittest

import numpy as np
import rtm_repair_memodaydory_hazelpineauk as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 322166001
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
        self.assertLess(max(r.verify([[z]], models, r.routes()).values()), 1e-10)

    def test_calibration(self):
        self.assertEqual(r.best({k: [0, 0.0] for k in r.GAINS}), "zero")
        w = np.arange(80.0)
        self.assertTrue(np.array_equal(w, r.signed(r.signed(w, -1), -1)))
