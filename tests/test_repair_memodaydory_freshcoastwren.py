import unittest

import numpy as np
import rtm_repair_memodaydory_freshcoastwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 305166001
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

    def test_initial(self):
        p = np.ones((2, 10, 2)) / 40
        b = r.Joint(p, [(0, 0, 1)] * 4, np.zeros(2), "memory")
        np.testing.assert_allclose(b.v.sum(0), r.moments(p), atol=1e-12)
