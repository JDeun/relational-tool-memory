import unittest

import numpy as np
import rtm_repair_memodaydory_winterportwren as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 307166001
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
        self.assertAlmostEqual(
            z["mixed"]["brier"], z["head"]["brier"] + z["end"]["brier"]
        )

    def test_origin(self):
        p = np.full((2, 10, 2), 0.025)
        v = np.array([0.25] * 3 + [1 / 24] * 6)[:, None, None] * r.moments(p)
        np.testing.assert_allclose(r.prior(v), np.full(4, 0.25))
