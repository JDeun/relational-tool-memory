import unittest

import numpy as np
import rtm_repair_memodaydory_bayshorerook as g


class TestProbe(unittest.TestCase):
    def test_bounds(self):
        r = np.random.default_rng(158256001)
        p = r.dirichlet(np.ones(4), 128)
        base = np.maximum(p[:, 0] + p[:, 2], p[:, 1] + p[:, 3])
        for k in range(2):
            v = g.value(g.q.Model(0.1, 0.72, 0.8), p, k)
            self.assertTrue((v >= base - 1e-14).all() and (v <= 1 + 1e-14).all())

    def test_common(self):
        d = g.Device(np.random.default_rng(158256003), 64, True)
        log = d.past()
        x = d.final(log, np.zeros(128, bool))
        y = d.final(log, np.ones(128, bool))
        self.assertTrue(y.mode[-1].all() and not x.mode.any())
        for a, b in zip(x, y):
            np.testing.assert_array_equal(a[:7], b[:7])

    def test_order(self):
        model = g.s.train(158256010, n=256, steps=(12, 8))
        for k in range(4):
            v = g.trial(158256100 + k, k, model, 32)
            self.assertEqual(v["scores"]["direct"], v["scores"]["memory"])
