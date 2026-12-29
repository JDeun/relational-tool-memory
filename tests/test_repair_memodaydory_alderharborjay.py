import unittest

import numpy as np
import rtm_repair_memodaydory_alderharborjay as g


class Route(unittest.TestCase):
    def test_public(self):
        trained = g.c.fit(173356001)
        _w, u, _, _a, _y, x = g.s.observe(g.job(173356002, 0, 64), trained[1][0])
        v = g.f.view(x, trained[1], np.zeros_like(u))
        out, _ = g.route(v, g.bank(trained[1][2]), [np.ones_like(u)] * 2)
        np.testing.assert_array_equal(out, np.where(x.x.mode, x.x.right, x.x.left))

    def test_winner(self):
        rng = np.random.default_rng(173356003)
        y = rng.random((192, 9))
        np.testing.assert_array_equal(
            g.f.t.vote(y),
            g.winner(np.broadcast_to(np.arange(9), y.shape), g.b.d.norm(y)),
        )

    def test_cases(self):
        trained = g.c.fit(173356004)
        for k in range(8):
            g.trial(173356101 + k, k, trained, 96)
