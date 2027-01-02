import unittest

import numpy as np
import rtm_repair_memodaydory_copperprinia as h


class Pairs(unittest.TestCase):
    def test_cost_and_stream(self):
        rng = np.random.default_rng(86399001)
        net = h.p.train(rng)
        r = h.p.h.maps(net).reshape(3, 12)
        bank = h.e.reference(rng, 0)
        t = h.f.make(h.p.hypotheses(net), h.f.design(rng, net, 10))[0]
        np.testing.assert_allclose(h.pairs(r).sum(-1), 1)
        direct = h.e.path(t, r, bank, "cycle")[1::2]
        actual = h.path(t, r, bank, "cycle")
        for x, y in zip(direct, actual, strict=True):
            self.assertEqual(x[0], y[0])
            np.testing.assert_allclose(x[1], y[1])

    def test_late_unread(self):
        seq = [[2 * i, None, 0.1 if i < 8 else 0.0] for i in range(1, 25)]
        self.assertEqual(h.options(seq)["bound"][0], 16)
