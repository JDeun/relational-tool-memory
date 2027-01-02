import unittest

import numpy as np
import rtm_repair_memodaydory_pearlbaypipit as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 324766001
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

    def test_folds(self):
        x = np.ones((320, 8))
        y = np.tile(np.repeat([0.0, 2.0], 8), 20)
        policy = r.split_policy(x, np.stack((y, y), 1), 2)
        self.assertTrue(np.all(policy[:8] > 0))
        self.assertTrue(np.all(policy[8:] == 0))
