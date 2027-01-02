import unittest

import numpy as np
import rtm_repair_memodaydory_sealark as f


class Mappings(unittest.TestCase):
    def test_prior(self):
        for n in (4, 8, 10):
            np.testing.assert_allclose(
                np.bincount(f.MODE, weights=f.weights(n))[:n], 1.0 / n
            )

    def test_alternative(self):
        p = f.a.params()
        rng = np.random.default_rng(77795001)
        w = f.d.draw(rng, 12, "local")
        x = f.d.history(w, rng.integers(8, size=12))
        s = f.track(x, p)
        np.testing.assert_allclose(f.evidence(s).sum(1), 1.0)
        np.testing.assert_allclose(f.select(s, 4), f.track(x, p, 4), atol=1.0e-14)
        f.test(w, p, rng)

    def test_meter(self):
        e, c = f.law(f.a.params(), 8)
        np.testing.assert_array_equal(e[0, :, :, 1:], -e[-1, :, :, 1:])
        np.testing.assert_array_equal(c[0], c[-1])
