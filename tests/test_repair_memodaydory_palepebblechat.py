import unittest

import numpy as np
import rtm_repair_memodaydory_palepebblechat as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 318966001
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
        self.assertEqual([len(x) for x in z["bounds"].values()], [15, 11, 7])

    def test_diagonal(self):
        w = np.zeros(76)
        w[48] = 1.0
        e = np.ones((9, 4))
        z = r.advance(e, np.ones((9, 6)), w)
        np.testing.assert_allclose(z[:, 0], 2 * np.tanh(0.5))
        self.assertEqual(z[:, 1:].sum(), 0.0)
