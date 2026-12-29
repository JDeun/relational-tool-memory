import unittest

import numpy as np
import rtm_repair_memodaydory_copperbayrail as r


class TestRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.w = r.train(151346001, n=3800)
        cls.plan = r.e.build(cls.p)

    def setUp(self):
        self.t = r.Tool(np.random.default_rng(151346002), (192, 2), self.p, 6)

    def test_independent(self):
        _log, x = r.prefix(self.t, self.plan)
        request, _ties, _score = r.options(self.t, self.plan, x, self.p)
        v = r.e.moments(self.plan, x * 7 + r.c.step(self.t, 5, request["memory"]).digit)
        a, b, z = r.normalized(v, 0)
        np.testing.assert_allclose(z, a * b)
        sig = r.observe_target(self.t)
        np.testing.assert_array_equal(
            r.solo((a, b, z), sig)[0], r.joint((a, b, z), sig)
        )

    def test_conditional(self):
        _log, x = r.prefix(self.t, self.plan)
        for w in [0.0, 0.5, 1.0]:
            end = r.ending(self.plan, x, r.c.symbol(*self.t.read(5)), self.p)
            a = r.values(end, w)
            b = r.values(end, w, True)
            np.testing.assert_allclose(a, b, atol=1.0e-14, rtol=0)
            self.assertTrue(np.all(a >= 4 / 9 - 1.0e-14))

    def test_tie(self):
        x = np.ones((4, 2))
        u = np.arange(4) % 2
        np.testing.assert_array_equal(r.choose(x, u), u)

    def test_after(self):
        _, x = r.prefix(self.t, self.plan)
        req = r.options(self.t, self.plan, x, self.p)[0]
        self.t.truth.clear()
        self.t.groups.clear()
        self.t._c.clear()
        self.t._noise.clear()
        after = r.options(self.t, self.plan, x, self.p)[0]
        for k, q in req.items():
            np.testing.assert_array_equal(q, after[k])

    def test_projection(self):
        _, x = r.prefix(self.t, self.plan)
        end = r.ending(self.plan, x, r.c.symbol(*self.t.read(5)), self.p)
        for j in [0, 1]:
            report = r.c.step(self.t, 5, np.full(192, j))
            v = r.e.moments(self.plan, x * 7 + report.digit)
            raw = end[0].copy()
            np.arange(192)
            bit = report.reply != report.b[:, j]
            raw[:, j] = np.where(bit[:, None], end[2][:, j], end[1][:, j])
            np.testing.assert_allclose(
                v, raw / raw[..., :3].sum(-1, keepdims=True), atol=1.0e-13, rtol=0
            )

    def test_fixture(self):
        t = r.trial(151346003, r.CASES[-1], self.p, self.w, self.plan, 1024)
        self.assertEqual(t["scores"]["direct"]["hits"], t["scores"]["memory"]["hits"])

    def test_edit(self):
        self.assertGreater(r.replay(self.t, self.plan, self.p)[1], 0)
