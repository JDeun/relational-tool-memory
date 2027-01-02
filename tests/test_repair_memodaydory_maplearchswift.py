import unittest

import numpy as np
import rtm_repair_memodaydory_maplearchswift as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 303366001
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

    def test_rates(self):
        np.testing.assert_allclose(
            r.coupling(np.zeros(2)), 0.16 * np.eye(2), atol=1e-12
        )
        z = r.coupling(np.array([0.1, 0.25]))
        self.assertLess(z[0, 1], 0.0)
        self.assertAlmostEqual(z[0, 1], z[1, 0])
