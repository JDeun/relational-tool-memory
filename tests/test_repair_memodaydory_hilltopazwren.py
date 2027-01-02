import unittest

import numpy as np
import rtm_repair_memodaydory_hilltopazwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 305566001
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
        self.assertEqual(z["offsets"][0]["scores"]["erase_now"][4], 0)

    def test_permutation(self):
        p = np.arange(40, dtype=float).reshape(2, 10, 2)
        b = r.Joint(p / p.sum(), [(0, 0, 0)] * 4, np.zeros(2), "memory")
        b.v *= np.arange(1, 7)[:, None, None] / 3.5
        for e in (True, False):
            np.testing.assert_allclose(r.disturb(b, e).sum(0), b.v.sum(0), atol=1e-12)
