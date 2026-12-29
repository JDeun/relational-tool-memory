import unittest

import numpy as np
import rtm_repair_memodaydory_springbaydove as s


class TestLifetime(unittest.TestCase):
    def test_chance(self):
        self.assertAlmostEqual(s.chance(s.r.POS, 6), 0.4)
        self.assertAlmostEqual(
            s.chance(s.r.NEG, 8), (0.5 + 0.5 / 7) ** 2 + 6 * (0.5 / 7) ** 2
        )

    def test_train(self):
        self.assertEqual(s.calibrate(163356001, 8, 1.0, s.r.POS), 1.0)

    def test_likelihood(self):
        rng = np.random.default_rng(163356002)
        t = s.b.Episode(rng, 256, 6, s.r.POS)
        t.observe()
        m = s.b.fit(163356003)
        z = s.queries(t, rng, 1.0)
        tab, _ = s.h.triples(m[2].kernel, 6)
        a, b = s.predict(t, m, tab, s.r.POS, z)
        rows, _ = s.h.respond(t, m, tab, z, (0.0, 0.0), s.b.features(t, m))
        np.testing.assert_allclose(a, s.b.direct(rows, s.r.POS), atol=2.0e-12)
        v, p, _, u = s.b.features(t, m)
        y = s.b.channels(t.x, t.inv, m[2].kernel, v, p, u)
        np.testing.assert_allclose(
            s.normalize(b), s.normalize(s.b.direct(y, s.r.POS)), atol=2.0e-12
        )
