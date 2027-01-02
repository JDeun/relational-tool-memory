import unittest

import numpy as np
import rtm_repair_memodaydory_pewterbrambling as r


class TestConditioning(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(151546001)
        self.p = r.b.Params()
        self.t = r.b.Tool(self.rng, (200, 2), self.p, 6)
        self.plan = r.e.build(self.p)

    def test_integral(self):
        x, y = self.rng.random((2, 1024))
        actual = x, y, x * y
        p = self.rng.dirichlet(np.ones(4), size=len(x))
        mood = p[:, 2] + p[:, 3], p[:, 1] + p[:, 3], p[:, 3]
        for s in ("joint", "own", "marginal"):
            np.testing.assert_allclose(
                r.expectation(mood, actual, s),
                r.enumerate_scores(mood, actual, s),
                rtol=0,
                atol=1.0e-14,
            )

    def test_martingale(self):
        log, _idx = r.b.prefix(self.t, self.plan)
        obs = r.c.symbol(*self.t.read(5))
        q, u, v, w = r.oracle(log, obs, self.p)
        np.testing.assert_allclose(u, v * (1 - q) + w * q)
        np.testing.assert_allclose(q[obs == 2], self.p.error)

    def test_own(self):
        r0 = self.rng.random((2, 512))
        x, y = r0
        model = x, y, x * y
        z = r.expectation(model, model, "own")
        single = 2 / 3 + np.maximum(7 - 15 * r0, 0) / 192
        np.testing.assert_allclose(z[:, 2], single.prod(0), rtol=0, atol=1.0e-15)

    def test_lost_history(self):
        p = r.b.Params(delta=0.5)
        log, _x = r.b.prefix(self.t, self.plan)
        for z in r.oracle(log, r.c.symbol(*self.t.read(5)), p)[1:]:
            np.testing.assert_allclose(z, 0.5)

    def test_blind(self):
        log, x = r.b.prefix(self.t, self.plan)
        obs = r.c.symbol(*self.t.read(5))
        end = r.b.ending(self.plan, x, obs, self.p)
        self.t.truth.clear()
        self.t._c.clear()
        self.t.groups.clear()
        _scored, err = r.integrate(log, obs, end, self.p)
        self.assertLess(err, 1.0e-14)

    def test_sample(self):
        out = r.trial(151546002, r.b.CASES[-1], self.p, self.plan, 384)
        self.assertEqual(out["scores"]["memory"][1], [0, 0, 0])
