import unittest

import numpy as np
import rtm_repair_memodaydory_evenwoodlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 312966001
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
        self.assertEqual(z["active"]["n"], 3)

    def test_perfect_signal(self):
        mark = np.eye(4)
        z = np.zeros((4, 4, 4, 1, 1, 1))
        for i in range(4):
            j = i // 2
            z[i, j, j, 0, 0, 0] = 0.25
        origin = z.sum((2, 3, 4, 5)).reshape(-1, 2, 4).sum(0)
        np.testing.assert_allclose(r.gains(z, origin, mark), [0.5, 0.5])
