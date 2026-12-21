import unittest

import numpy as np
import rtm_repair_writevalue_fit as f
from rtm_repair_writevalue_check import refit


class Fit(unittest.TestCase):
    def test_shrinkage_and_symmetry(self):
        rng = np.random.default_rng(7234)
        d, a, c = rng.random((3, 90))
        a = 2 * a - 1
        y = rng.integers(-1, 2, (90, 2))
        w = rng.random(90)
        w /= w.sum()
        beta = f.fit(d, a, c, y, w)
        np.testing.assert_allclose(beta, refit(-d, -a, c, y, w), rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            f.fit(d, a, c, np.ones_like(y), w)[:, 0], 1.0, atol=1e-12
        )
        with self.assertRaises(ValueError):
            f.fit(d, a, c, y, w * 2)

    def test_weights(self):
        p = f.probabilities(np.full((5, 5, 17), 1 / 17))
        np.testing.assert_allclose(p.sum((0, 2, 3, 4)), [0.7, 0.1, 0.1, 0.1])
        np.testing.assert_allclose(p.sum((0, 1, 2)), [[0.72, 0.08], [0.08, 0.12]])

    def test_development(self):
        self.assertLess(max(f.DEVELOPMENT), 7225)
        self.assertEqual(len(f.DEVELOPMENT), len(set(f.DEVELOPMENT)))
