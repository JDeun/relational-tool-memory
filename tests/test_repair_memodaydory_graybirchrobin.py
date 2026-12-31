import unittest

import numpy as np
import rtm_repair_memodaydory_graybirchrobin as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 322366001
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
        self.assertEqual(z["scores"]["mirror"], z["scores"]["plus"])
        self.assertLess(max(r.a.verify([[z]], models, r.routes()).values()), 1e-10)

    def test_involution(self):
        w = r.torch.arange(80)
        self.assertTrue(np.array_equal(r.flip(r.flip(w)), w))
        self.assertTrue(np.array_equal(r.flip(w)[48:72], -w[48:72]))
