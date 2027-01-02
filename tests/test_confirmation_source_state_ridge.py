import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_state_ridge as m


class StateRidge(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5661)
        self.x = rng.normal(size=(2673, 8)) * np.linspace(0.05, 2, 8) + 0.35
        self.pairs = rng.integers([0, 0], [40, 257], size=(64, 128, 2))
        self.rates = np.tile([0.175, 0.384], (64, 1))
        self.rates[7] = [0.6, 0.85]

    def test_against_augmented_least_squares(self):
        theta = m.fit(self.x, self.pairs, self.rates)
        out = m.predict(self.x, theta)
        self.assertEqual(theta.shape, (64, 9))
        self.assertEqual(theta.dtype, np.float64)
        self.assertEqual(out.shape, (64, 2673))
        self.assertEqual(out.dtype, np.float64)
        for i in (0, 7, 63):
            rows, k = self.pairs[i].T
            low, high = self.rates[i]
            z = (k / 256 - (high + low) / 2) / (high - low)
            sample = self.x[rows]
            mean = sample.mean(0)
            scale = sample.std(0, ddof=0) * np.sqrt(8)
            design = (self.x - mean) / scale
            w = np.linalg.lstsq(
                np.vstack([design[rows], 4 * np.eye(8)]),
                np.r_[z - z.mean(), np.zeros(8)],
                rcond=None,
            )[0]
            ref = np.r_[w / scale, 0.5 - mean @ (w / scale)]
            np.testing.assert_allclose(theta[i], ref, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(
                out[i], np.clip(0.5 + design @ w, 0, 1), atol=1e-13, rtol=0
            )
            self.assertAlmostEqual((sample @ theta[i, :8] + theta[i, 8]).mean(), 0.5)

    def test_excludes_unseen_features_and_ignores_sample_constants(self):
        self.x[:40, 2] = 0.1
        self.x[:40, 6] = -0.3
        self.pairs[1, :, 0] = 4
        theta = m.fit(self.x, self.pairs, self.rates)
        np.testing.assert_array_equal(theta[:, [2, 6]], 0)
        np.testing.assert_array_equal(theta[1], np.r_[np.zeros(8), 0.5])
        shifted = self.x.copy()
        shifted[40:] *= 1e140
        other = m.fit(shifted, self.pairs, self.rates)
        np.testing.assert_array_equal(theta, other)
        pred = m.predict(shifted, other)
        self.assertTrue((pred[:, 40:] == 1).any())
        self.assertTrue((pred[:, 40:] == 0).any())
        np.testing.assert_array_equal(pred[1], 0.5)

    def test_scale_floor_and_zero_information(self):
        x = np.zeros_like(self.x)
        x[:2, 0] = [-1e-10, 1e-10]
        self.pairs[:] = np.tile([[0, 64], [1, 192]], (64, 1))
        self.rates[:] = [0.25, 0.75]
        self.rates[1] = [0.3, 0.3]
        self.pairs[2, :, 1] = 7
        with np.errstate(all="raise"):
            theta = m.fit(x, self.pairs, self.rates)
        scale = 1e-8 * np.sqrt(8)
        d = 1e-10 / scale
        expected = 128 * d * 0.5 / (128 * d**2 + 16) / scale
        np.testing.assert_allclose(theta[0, 0], expected, rtol=1e-13)
        np.testing.assert_array_equal(theta[1:3, :8], 0)
        np.testing.assert_array_equal(m.predict(x, theta)[1:3], 0.5)

    def test_invalid_inputs(self):
        for bad in (self.x[:, :-1], self.x * np.nan, self.x.astype(complex)):
            with self.assertRaises(ValueError):
                m.fit(bad, self.pairs, self.rates)
            with self.assertRaises(ValueError):
                m.predict(bad, np.ones((64, 9)))
        for theta in (np.zeros((64, 8)), np.ones((63, 9)), np.full((64, 9), np.inf)):
            with self.assertRaises(ValueError):
                m.predict(self.x, theta)
        with self.assertRaises(ValueError):
            m.fit(self.x, self.pairs[:, :-1], self.rates)
        with self.assertRaises(ValueError):
            m.fit(self.x, self.pairs, self.rates[:, ::-1])


if __name__ == "__main__":
    unittest.main()
