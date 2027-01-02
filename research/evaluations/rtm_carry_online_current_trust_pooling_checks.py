"""Check hierarchical shrinkage and identification of within-cell effects."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_pooling_score as score

fit = score.fit


class Pooling(unittest.TestCase):
    def test_empty_and_shrink(self):
        keys = {k: np.array([0]) for k in fit.study.SIZES}
        base, _ = fit.pool(keys, np.ones(1), np.zeros(1), np.ones(1), 1.0)
        self.assertAlmostEqual(base[0], 0.5**5)
        self.assertAlmostEqual(base[1], 0.5**4)
        self.assertAlmostEqual(base[-1], 0.5)
        z = np.empty(0)
        c, t, err = fit.fit_cell(np.empty((0, 4)), z, z, z, 0.4)
        self.assertFalse(c.any() or t.any() or err)

    def test_residual(self):
        r = np.random.default_rng(2528)
        x = r.normal(size=(15, 4))
        w, d, e = r.uniform(size=(3, 15))
        mean, t, err = fit.fit_cell(x, w, d, e, 0.4)
        np.testing.assert_allclose(
            mean, np.average(x, weights=w * d * d, axis=0), atol=1e-13, rtol=0
        )
        a = np.vstack(
            [(x - mean) * (d * np.sqrt(w))[:, None], np.eye(4) * np.sqrt(0.4)]
        )
        b = np.r_[np.sqrt(w) * e, np.zeros(4)]
        np.testing.assert_allclose(
            t, np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-12, rtol=0
        )
        self.assertLess(err, 1e-12)

    def test_adjust(self):
        base = np.array([0.1, 0.9])
        p = {"centers": [[1.0], [0.0]], "coef": [[1.0], [-1.0]]}
        v = score.adjust(np.array([[0, 1], [0, 1]]), base, np.array([[1.0], [-1.0]]), p)
        np.testing.assert_array_equal(v, [[0.1, 0.0], [0.0, 1.0]])
        self.assertEqual(len(set(score.MAIN)), 12)


if __name__ == "__main__":
    unittest.main()
