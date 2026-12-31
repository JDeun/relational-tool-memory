import unittest

import numpy as np
import rtm_repair_memodaydory_willowcoastrobin as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 306166001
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
        self.assertEqual(np.sum(z["mixed"]["matrix"]), 20)

    def test_mass(self):
        np.testing.assert_allclose(r.groups(r.MASS), np.ones(4) / 4)
        self.assertAlmostEqual(r.rate(0, 1), 0.74)
        self.assertAlmostEqual(r.rate(1, 1), 0.1)
