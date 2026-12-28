import unittest

import numpy as np
import rtm_repair_memodaydory_fernmerlin as f


class Comparison(unittest.TestCase):
    def test_rational(self):
        h = np.random.default_rng(88101).multinomial(8, np.ones(16) / 16).reshape(4, 4)
        t, p = f.t.compact(h, 16, 10)
        w, z = f.mix(*f.candidates(h[None], [(1 / 16, 0.1)])[:2])
        np.testing.assert_allclose(z[0], np.array(p, dtype=float) / (float(t) * 100))
        self.assertTrue(np.isfinite(w).all())

    def test_empty(self):
        out, w = f.predict(np.zeros((1, 8, 4), int))
        np.testing.assert_allclose(w, 0.5)
        for p in out.values():
            np.testing.assert_allclose(p, 0.25)

    def test_world(self):
        rng = np.random.default_rng(88102)
        for env in f.CASES:
            np.testing.assert_allclose(f.world(rng, 8, 4, env).sum(2), 1)
