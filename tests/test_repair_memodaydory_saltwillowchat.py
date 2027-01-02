import unittest

import numpy as np
import rtm_repair_memodaydory_saltwillowchat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 314366001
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
        self.assertEqual(len(z["local"]), 20)
        self.assertLess(z["numeric"][1], 1e-6)

    def test_empty_belief(self):
        p = np.full((2, 10, 2), 1 / 40)
        b = r.Signed(p, [(None, None, 1)] * 4, np.zeros(47))
        np.testing.assert_equal(b.h.shape, (9, 4))
        np.testing.assert_allclose(b.distribution().sum(0), p)
