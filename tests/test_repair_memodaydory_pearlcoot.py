import unittest

import numpy as np
import rtm_repair_memodaydory_pearlcoot as b


class TestUnsupervised(unittest.TestCase):
    def setUp(self):
        self.p = b.Params()
        self.t = b.Tool(np.random.default_rng(150346001), (100, 2), self.p, b.STEPS)
        self.r = b.observe(self.t)

    def test_memory(self):
        w = b.forward(self.r, self.p)
        np.testing.assert_allclose(w.sum(axis=0), 1)
        for f in [b.direct, b.compact]:
            np.testing.assert_allclose(
                f(self.r, self.p), b.project(w, self.p), atol=1.0e-14, rtol=0
            )

    def test_parameter_limits(self):
        for p in [b.Params(delta=0.5), b.Params(0.2, 0.2, 0.2), b.Params(delta=0.85)]:
            np.testing.assert_allclose(
                b.direct(self.r, p), b.compact(self.r, p), atol=1.0e-14, rtol=0
            )
        np.testing.assert_allclose(b.compact(self.r, b.Params(delta=0.5)), 0.5)

    def test_same_outcome(self):
        s = self.r[0]
        np.testing.assert_array_equal(s.v, self.t.do(0, s.s))

    def test_only_observations(self):
        p = b.estimate(self.r)
        self.t.truth.clear()
        self.t.groups.clear()
        self.t._c.clear()
        self.assertEqual(p, b.estimate(self.r))

    def test_history(self):
        old = b.forward(self.r, self.p)
        prefix = b.forward(self.r[:3], self.p)
        np.testing.assert_array_equal(old, b.forward(self.r[3:], self.p, prefix))
        self.assertGreater(b.edit(self.r, self.p, *self.t.read(b.STEPS))[0], 0)

    def test_model(self):
        model = b.fit(150346002, 4096)
        p = model.dynamics
        self.assertTrue(0 < p.low < p.high < 1)
        self.assertLess(abs(p.error - 0.125), 0.025)
        self.assertLess(abs(p.delta - 0.05), 0.04)
        out = b.trial(150346003, self.p, model, 512)
        self.assertEqual(
            out["scores"]["memory"]["hits"], out["scores"]["external"]["hits"]
        )

    def test_uninformative(self):
        self.assertRaises(ValueError, b.estimate, b.observe(self.t, "passive"))

    def test_agree(self):
        s = self.r[0]
        self.assertRaises(ValueError, b.estimate, [s._replace(a=s.b)] * 6)

    def test_support(self):
        r = self.r[0]
        rows = [r._replace(a=r.b)] * 6
        a, b0 = r.a, ~r.a
        q = b.answer(b.agreement_rate(rows, a, b0), a, b0)
        np.testing.assert_allclose(q, 1 / 3)
        self.assertTrue(np.isfinite(q).all())
