import unittest

import numpy as np
import rtm_repair_memodaydory_greenmerlin as m


class Ring(unittest.TestCase):
    def test_log(self):
        rng = np.random.default_rng(100999001)
        w = rng.dirichlet(np.ones(81), 16)
        rho = 0.8
        x, _u = m.features(w, rho)
        cue = m.f.c.drawsign(rng, (16, 4))
        tab = m.f.read(x, cue)
        bits = m.f.f.S[None] * cue[:, None]
        mu = rho * (w @ m.f.f.R)
        phi = rho**2 * (w @ m.f.RING)
        a = mu[:, None] * bits
        pair = (1 + a + np.roll(a, -1, axis=2) + phi[:, None] * m.f.ring(bits)) / 4
        check = m.f.prob.unit((pair / ((1 + a) / 2)).prod(-1))
        np.testing.assert_allclose(check, tab, rtol=0, atol=1e-13)

    def test_one_pair(self):
        mu = np.array([[0.0, 0.16, 0.0, 0.0]])
        link = np.array([[0.56, 0.0, 0.0, 0.0]])
        bits = m.f.f.S
        tab = m.f.read(m.coefficients(mu, link), np.ones((1, 4)))
        np.testing.assert_allclose(tab @ bits, mu, atol=1e-12, rtol=0)
        np.testing.assert_allclose(tab @ m.f.PRODUCT, link, atol=1e-12, rtol=0)

    def test_shrink(self):
        p = m.shrink(
            {
                "memory": (1.4, 0.0, -1.0),
                "simple": (0.6, 2.0, 0.0),
                "tab": 0.4,
                "adapter": 1.4,
            }
        )
        np.testing.assert_allclose(p["memory"], [1.1, 0.75, -0.25])
        self.assertEqual(p["full"], (1.4, 0.0, -1.0))
