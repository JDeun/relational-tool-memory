import unittest

import numpy as np
import rtm_repair_memodaydory_sunwardwillow as c


class Choices(unittest.TestCase):
    def test_gain(self):
        tail = np.array([[-1.0, 1.0], [0.0, 0.5]])
        q = np.array([[1.0, -1.0], [0.0, 0.0]])
        p = np.array([0.5, 0.5])
        d = np.array([[0.2, 0.2, 0.6], [0.4, 0.2, 0.4]])
        m = np.ones(2)
        for g in (m, m * 0):
            ref = c.destination(tail, q, p, m, g, d)
            np.testing.assert_allclose(
                ref,
                c.gain(tail * np.array([[0.4], [0.0]]), q, p, m, g),
                rtol=0,
                atol=1.0e-12,
            )

    def test_transfer(self):
        s = 213356001
        p = c.sparse.train(s)
        for k in (0, 7):
            x = c.trial(
                s + 100 * k, k, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), p, 48
            )
            self.assertEqual(len(x["info"]["transitions"]), 48)
            self.assertEqual(len(x["info"]["unseen"]), 76)
            self.assertEqual(x["scores"]["guarddirect"], x["scores"]["protected"])
