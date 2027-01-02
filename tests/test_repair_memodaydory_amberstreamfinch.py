import unittest

import numpy as np
import rtm_repair_memodaydory_amberstreamfinch as n


class Neural(unittest.TestCase):
    def test_gradient(self):
        s = 211956001
        r = n.fresh(s, 37)
        data = (
            r.normal(size=(15, 6)),
            r.normal(size=(15, 9)),
            r.uniform(size=15),
            r.integers(-1, 2, size=15),
        )
        p = n.init(s)
        self.assertEqual(sum(z.size for z in p), 143)
        for mode in n.MODES:
            g = n.loss(p, data, mode)[1]
            for w, b in zip(p, g, strict=True):
                for i in np.ndindex(w.shape):
                    tmp = w[i]
                    w[i] = tmp + 1.0e-5
                    high = n.loss(p, data, mode)[0]
                    w[i] = tmp - 1.0e-5
                    low = n.loss(p, data, mode)[0]
                    w[i] = tmp
                    self.assertAlmostEqual((high - low) / 2.0e-5, b[i], 8)

    def test_training(self):
        z = 211956002
        data = n.development(z)
        self.assertEqual(len(data[2]), 1024)
        for mode in n.MODES:
            p = n.optimize(z, data, mode)
            self.assertLess(n.loss(p, data, mode)[0], n.loss(n.init(z), data, mode)[0])

    def test_result(self):
        s = 211956004
        p = n.train(s)
        w = n.core.a.c.fit(s + 50)
        for k in (0, 4, 7):
            row = n.trial(s + 100 * k, k, w, n.core.sensor.learn(s), p, 48)
            self.assertEqual(row["scores"]["directfit"], row["scores"]["protected"])
            self.assertEqual(len(row["info"]["unseen"]), 64)
            self.assertGreater(row["info"]["neural"][3], 0)
