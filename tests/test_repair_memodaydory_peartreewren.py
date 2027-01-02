import unittest

import numpy as np
import rtm_repair_memodaydory_peartreewren as c


class Movement(unittest.TestCase):
    def test_redirect(self):
        u = np.array([0.3, 0.55, 0.7, 0.4])
        z = np.zeros(4)
        o = np.ones(4)
        weak = (o * 0.5, u, u)
        strong = (u, z, o)
        q = c.redirect(
            o, z, o.astype(bool), u, [weak, strong], np.array([0, 2]), np.array([0, 1])
        )
        np.testing.assert_array_equal(q[0], [1, 3])
        np.testing.assert_array_equal(q[1], [1, 1])
        np.testing.assert_allclose(q[3], [0.45, 0.4])

    def test_tie(self):
        u = np.array([0.4, 0.6])
        branch = (u, np.zeros(2), np.ones(2))
        q = c.redirect(
            np.ones(2),
            np.zeros(2),
            np.ones(2, bool),
            u,
            [branch, branch],
            np.array([1]),
            np.array([1]),
        )
        self.assertEqual((q[0][0], q[1][0]), (1, 1))

    def test_calls(self):
        s = 215356001
        model = c.router.train(s)
        rate = c.core.sensor.learn(s)
        t = c.core.a.c.fit(s + 50)
        for k in (2, 7):
            r = c.trial(s + 100 * k, k, t, rate, model, 64)["info"]
            q = r["offer"]
            self.assertEqual(q[0], q[8])
            self.assertEqual(q[0], q[12])
            self.assertEqual(q[0] - q[4], q[10])
            self.assertEqual(q[0], r["review"][3])
            self.assertEqual(len(r["unseen"]), 88)
