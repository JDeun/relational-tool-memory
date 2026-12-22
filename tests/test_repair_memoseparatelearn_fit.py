"""Synthetic ticket, fold isolation and weighted regression checks."""

import unittest

import numpy as np
import rtm_repair_memoseparatelearn_fit as f


class Advantage(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(281)
        self.m = rng.normal(size=(3, 64, 2, 2, 2, 3))
        self.v = rng.integers(-1, 2, self.m.shape[:-1])

    def test_fold_isolation(self):
        c, w = f.fit(self.m, self.v)
        self.assertEqual(c.shape, (169, 64, 2, 2, 2, 2))
        self.assertEqual(c.dtype, np.int8)
        self.assertEqual(w.shape, (4, 2, 14))
        np.testing.assert_array_equal(w[:, 1, 8:], 0)
        # Reversing all corrected answers for the four held-out fields
        # must have no effect on their own learned allocation rule.
        v = self.v.copy()
        v[:, 16:32] *= -1
        changed, other = f.fit(self.m, v)
        np.testing.assert_array_equal(c[:, 16:32], changed[:, 16:32])
        np.testing.assert_array_equal(w[1], other[1])
        self.assertFalse(np.allclose(w[0], other[0]))
        m = self.m.copy()
        m[:, 16:32] *= 123
        _, alternative = f.fit(m, v)
        np.testing.assert_array_equal(w[1], alternative[1])

    def test_target_sign_and_tie(self):
        key = np.zeros_like(self.m)
        votes = np.ones_like(self.v)
        old = votes * (1 - 2 * np.arange(2)[:, None])
        late = votes * (1 - 2 * np.arange(2))
        i, j = np.indices((13, 13)).reshape(2, -1)
        for v, expected in [(old, 2), (late, 0), (votes, 1)]:
            c, w = f.fit(key, v)
            _, target = f._training(v[np.ones_like(i)], i, j)
            np.testing.assert_array_equal(1 + f.sign(target), expected)
            # A linear fit can reverse sign at rare, imbalanced audits.
            # Check its tickets against the fitted equation independently.
            design = np.column_stack((np.ones_like(i), (1 + i) / 14, (1 + j) / 14))
            prediction = design @ w[0, :, :3].T
            np.testing.assert_array_equal(c[:, 0, 0, 0, 0], 1 + f.sign(prediction))
            np.testing.assert_array_equal(c[2 * 13 + 2], expected)
            if expected == 1:
                np.testing.assert_array_equal(c, 1)
            np.testing.assert_array_equal(w[:, :, 3:], 0)
            # The average advantage is the marginal error of the slot
            # the synthetic reader follows, with the appropriate sign.
            mean = f.RATES.mean()
            np.testing.assert_allclose(
                w[:, :, 0] + w[:, :, 1:3].sum(-1) * (1 + 12 * mean) / 14,
                (expected - 1) * mean,
                atol=1e-12,
            )

    def test_direction_features(self):
        m = np.array([[1.0, 1.0, -2.0], [1e-14, 0.0, 0.5], [2.0, -1.0, 2.1]]).reshape(
            3, 1, 1, 1, 1, 3
        )
        x = f._features(m, np.array([0, 6, 2]), np.array([12, 1, 4])).reshape(3, 13)
        np.testing.assert_allclose(
            x[0],
            [1 / 14, 13 / 14, 1, 1, 2, 1 / 14, 26 / 14, 1, -2, 1, 0, 1 / 14, -26 / 14],
        )
        np.testing.assert_array_equal(x[:, 9:11], [[1, 0], [0, 1], [0, 1]])
        np.testing.assert_array_equal(
            x, f._features(-m, np.array([0, 6, 2]), np.array([12, 1, 4])).reshape(3, 13)
        )

    def test_raw_coefficients(self):
        rng = np.random.default_rng(54)
        x = rng.normal(size=(55, 13))
        x[:, 4] = 1
        x[:, 11] *= 1e-14
        y = rng.normal(size=55)
        mass = rng.uniform(size=55)
        actual = f._weights(x, y, mass)
        w = mass / mass.sum()
        mean = np.average(x, axis=0, weights=w)
        scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
        use = scale > 1e-12
        standardized = np.zeros_like(x)
        standardized[:, use] = (x[:, use] - mean[use]) / scale[use]
        for row, n in enumerate((13, 7)):
            design = np.column_stack((np.ones(len(w)), standardized[:, :n]))
            penalty = np.diag([0] + [0.1] * n)
            lhs = np.vstack((np.sqrt(w)[:, None] * design, penalty))
            rhs = np.r_[np.sqrt(w) * y, np.zeros(n + 1)]
            coefficients = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            np.testing.assert_allclose(
                actual[row, 0] + x @ actual[row, 1:],
                design @ coefficients,
                atol=1e-12,
                rtol=0,
            )
        np.testing.assert_array_equal(actual[:, [5, 12]], 0)

    def test_reject(self):
        with self.assertRaises(ValueError):
            f.fit(self.m[0], self.v)
        with self.assertRaises(ValueError):
            f.fit(self.m, self.v + 3)
        self.m.flat[0] = np.nan
        with self.assertRaises(ValueError):
            f.fit(self.m, self.v)
