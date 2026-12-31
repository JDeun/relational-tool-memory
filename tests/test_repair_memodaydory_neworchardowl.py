import unittest

import numpy as np
import rtm_repair_memodaydory_neworchardowl as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 309366001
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

    def test_hull(self):
        left = np.array([0.52, 0.0, 0.48, 0.0])
        right = np.array([0.0, 0.52, 0.48, 0.0])
        y = np.eye(4)[2]
        self.assertEqual(r.possible(y, left, right), [1, 0])
        self.assertEqual(r.possible(y, np.eye(4)[0], np.eye(4)[1]), [1, 1])
        self.assertEqual(r.possible(y, y, y), [0, 0])
