import unittest

import numpy as np
import rtm_repair_memodaydory_peachwren as p


class Window(unittest.TestCase):
    def test_baseline(self):
        rng = np.random.default_rng(77594001)
        w = p.d.draw(rng, 24, "cause")
        x = p.d.history(w, rng.integers(8, size=24))
        param = p.a.params()
        s, l = p.track(x, param)
        np.testing.assert_allclose(s.sum((2, 3)), 1.0)
        np.testing.assert_allclose(s[:, 0], p.a.forward(param, x)[0])
        np.testing.assert_allclose(
            p.take(p.read(s[:, 0], param), w.task),
            p.a.read(param, s[:, 0], w.task)[0],
            atol=1e-12,
        )
        self.assertTrue((l > 0).all())

    def test_no_evidence(self):
        rng = np.random.default_rng(77594002)
        x = p.d.prefix(p.d.draw(rng, 24, "brief"))
        x[:, 4:] = 0.0
        scores, rates = p.compare(x, p.a.params())
        np.testing.assert_allclose(rates, 0.5)
        np.testing.assert_allclose(scores["free"], 0.0, atol=1e-12)

    def test_preserve(self):
        rng = np.random.default_rng(77594003)
        q = rng.random((5, 3, 16))
        s = p.branches(q, p.a.params())
        np.testing.assert_allclose(s[:, 2].sum(1), q.sum(1))
        np.testing.assert_allclose(s[:, 1].sum(2), q.sum(2))
