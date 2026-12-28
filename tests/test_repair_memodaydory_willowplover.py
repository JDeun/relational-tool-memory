import unittest

import numpy as np
import rtm_repair_memodaydory_willowplover as g


class ClosedForm(unittest.TestCase):
    def test_expected(self):
        p = g.a.params()
        w = g.d.draw(np.random.default_rng(77993001), 16, "slot")
        s = g.f.track(g.d.prefix(w), p)
        emit = g.f.law(p, 7)[0]
        v = g.values(s, p)
        for j in range(8):
            pair = 0
            cause = 0
            for sign in (-1, 1):
                x = np.zeros((len(s), 4, 3))
                x[:, j // 2, 1 + j % 2] = sign
                state = g.f.assimilate(s, x, emit)
                factor = (
                    1 + sign * emit[:, :, j // 2, 1 + j % 2, None] * g.a.SIGN[:, j // 2]
                )
                prob = (s * factor).sum((1, 2, 3)) / 2
                pair += prob * abs(g.f.read(state @ p[1], p)).mean((1, 2))
                cause += prob * g.f.evidence(state).max(1)
            np.testing.assert_allclose(pair, v["pair"][:, j], atol=1e-12)
            np.testing.assert_allclose(cause, v["cause"][:, j], atol=1e-12)

    def test_commit(self):
        p = g.a.params()
        w = g.d.draw(np.random.default_rng(77993002), 16, "meter")
        s = g.f.track(g.d.prefix(w), p)
        ids = g.choices(s, p)["pair"]
        z, _ = g.predict(s, p, w, ids)
        full = g.f.track(g.d.history(w, ids), p)
        np.testing.assert_allclose(z, g.p.take(g.f.read(full, p), w.task), atol=1e-12)
