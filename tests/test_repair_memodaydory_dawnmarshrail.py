import unittest

import numpy as np
import rtm_repair_memodaydory_dawnmarshrail as d


class TestShare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.w = d.train(150746001, n=1700)
        cls.bank = d.c.compile_bank(cls.p)
        cls.cache = d.table(cls.p)

    def sample(self):
        return d.Tool(np.random.default_rng(150746002), (300, 2), d.CASES2[-1], 6)

    def test_prior(self):
        q = np.tile(d.c.MIX, (10, 2, 1))
        x = np.random.default_rng(150746003).random(q.shape)
        np.testing.assert_allclose(d.combine((q, x)), (q * x).sum(-1))

    def test_last(self):
        t = self.sample()
        log, x = d.c.execute(t, self.bank)
        np.testing.assert_allclose(
            d.predict(self.cache, x), d.full(log, self.p), atol=1.0e-14, rtol=0
        )

    def test_flip(self):
        t = self.sample()
        log, x = d.c.execute(t, self.bank)
        twice = d.replace_first(d.replace_first(log))
        np.testing.assert_array_equal(x, d.c.address(twice))
        np.testing.assert_array_equal(twice[0].reply, log[0].reply)

    def test_axis(self):
        t = self.sample()
        _log, x = d.c.execute(t, self.bank)
        np.testing.assert_allclose(
            d.predict(self.cache, x[:, ::-1]), d.predict(self.cache, x)[:, ::-1]
        )

    def test_prior_residual(self):
        t = self.sample()
        log, _x = d.c.execute(t, self.bank)
        a, b = t.read(6)
        np.testing.assert_allclose(
            d.residual(self.p, np.zeros_like(self.w), log, a, b),
            d.answer(sum(self.p[:2]) / 2, a, b),
        )

    def test_offline(self):
        t = self.sample()
        rows = d.observe(t)
        trace = d.offline(rows, self.bank, t.coins)
        log, x = d.c.execute(t, self.bank)
        self.assertEqual(d.c.changes(trace, log), 0)
        np.testing.assert_array_equal(d.c.address(trace), x)

    def test_arms(self):
        for name in d.ARMS:
            r = d.serve(
                self.sample(),
                self.p,
                self.w,
                self.bank,
                self.bank if name == "persistent" else self.cache,
                name,
            )
            self.assertEqual(len(r[0]), 6)

    def test_budget(self):
        self.assertEqual(len(set(d.schedule())), 42)

    def test_different_rules(self):
        out = d.trial(
            150746004, d.CASES2[-1], self.p, self.w, self.bank, self.cache, 480
        )
        self.assertEqual(
            out["scores"]["external"]["hits"], out["scores"]["memory"]["hits"]
        )
