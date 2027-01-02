import unittest

import numpy as np
import rtm_repair_memodaydory_bluevallelark as b


class Review(unittest.TestCase):
    def test_bayes(self):
        for r in [0.501, 0.8, 0.999]:
            u = np.linspace(0.0, 1.0, 101)
            p, y, z = b.branches(u, r)
            np.testing.assert_allclose(p * z + (1.0 - p) * y, u, atol=1e-13)
            self.assertTrue(np.all(y <= z + 1.0e-13))

    def test_identity(self):
        f = np.array([0, 1, 1, 0])
        a = 1 - f
        m = np.array([1, 1, 0, 0])
        ask = b.switch(206756006, f, f, a, m)
        np.testing.assert_array_equal(ask(np.arange(4), np.zeros(4, int)), m)
        ix = np.array([1, 2])
        np.testing.assert_array_equal(
            ask(ix, np.ones(2, int)), ask(ix[::-1], np.ones(2, int))[::-1]
        )

    def test_gate(self):
        base = 206756001
        trained = b.current.a.c.fit(base + 50)
        r = b.learn(base)
        for j in [0, 2, 6]:
            t = {}
            row = b.trial(base + 100 * j, j, trained, r, 64, tape=t)
            info = row["info"]
            self.assertEqual(sum(info["signals"][4:]), info["review"][3])
            self.assertEqual(len(t["ids"]), len(set(t["ids"] // 2)))
            self.assertEqual(info["safeoriginal"][3], 0)
