import unittest

import numpy as np
import rtm_repair_memodaydory_bluebeakjet as q


class Options(unittest.TestCase):
    def test_unchanged(self):
        rng = np.random.default_rng(81199001)
        dev = q.c.draw(rng, 16, 7)
        net = q.d.model(np.ones(16) / 16, [0.7, 0.5])
        s = q.assess(dev, net, q.e.matrix(net), np.zeros(16, bool))
        for key in ("oracle", "stale"):
            self.assertEqual(s["scores"][key], s["scores"]["original"])

    def test_first(self):
        rng = np.random.default_rng(81199002)
        t = rng.uniform(0.01, 0.5, size=(8, 9, 9, 22))
        _p, _ids, v, g, h = q.options(t, rng.integers(3, size=(8, 4)))
        for i in range(8):
            plan = q.e.Plan(np.full(8, i), q.h.second(g, np.full(8, i)).branches)
            value = (q.e.value(g, plan) + q.e.value(h, q.h.second(h, plan.first))) / 2
            np.testing.assert_allclose(value, v[:, i], atol=1.0e-11, rtol=0)
