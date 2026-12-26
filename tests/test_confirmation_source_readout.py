import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_readout as m


class FrozenReadout(unittest.TestCase):
    def test_weighted_fit_matches_augmented_least_squares(self):
        rng = np.random.default_rng(5645)
        states = rng.normal(size=(31, 8)) * np.linspace(0.05, 2, 8) + 0.4
        counts = rng.integers(0, 9, len(states))
        probs = rng.uniform(0.01, 0.99, len(states))
        # Repeat events and penalize only the first eight columns.
        x = np.repeat(np.column_stack((states, np.ones(len(states)))), counts, axis=0)
        y = np.repeat(np.log(probs / (1 - probs)), counts)
        penalty = np.sqrt(1e-6 * len(x)) * np.eye(8, 9)
        ref = np.linalg.lstsq(
            np.vstack((x, penalty)), np.r_[y, np.zeros(8)], rcond=None
        )[0]
        got = m.fit(states, counts, probs)
        self.assertEqual(got.shape, (9,))
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(m.fit(states, counts * 5, probs), got, atol=1e-12)

    def test_unseen_rows_excluded_and_scalar_closed_form(self):
        states = np.zeros((4, 8))
        states[:2, 0] = [1, 3]
        states[2:] = np.nan
        got = m.fit(states, [3, 1, 0, 0], [0.25, 0.75, np.nan, 0])
        slope = 0.75 * np.log(3) / (0.75 + 1e-6)
        ref = np.r_[slope, np.zeros(7), -0.5 * np.log(3) - 1.5 * slope]
        np.testing.assert_allclose(got, ref, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(got, m.fit(states[:2], [3, 1], [0.25, 0.75]))

    def test_degenerate_design_and_stable_sigmoid(self):
        states = np.ones((2, 8), dtype=np.float32)
        theta = m.fit(states, [5, 0], [0.9, 0.1])
        np.testing.assert_array_equal(theta[:8], 0)
        np.testing.assert_allclose(m.predict(states, theta), [0.9, 0.9])
        x = np.zeros((5, 8))
        x[:, 0] = [-1000, -np.log(3), 0, np.log(3), 1000]
        with np.errstate(all="raise"):
            pred = m.predict(x, [1] + [0] * 8)
        np.testing.assert_allclose(pred, [0, 0.25, 0.5, 0.75, 1], rtol=1e-15)

    def test_feature_order_and_bounds(self):
        rows = np.array([[0, 1, 4], [32, 8, 0]], dtype=np.int8)
        features = m.raw_features(rows)
        self.assertEqual(features.dtype, np.float64)
        np.testing.assert_allclose(
            features,
            [
                [-0.8, -0.3, 1.2, 0.64, 0.09, 1.44, 0.24, -0.96],
                [3.2, 3.2, -0.8, 10.24, 10.24, 0.64, 10.24, -2.56],
            ],
        )
        for bad in ([[33, 8, 8]], [[0, -1, 0]], [[0, 1, 8.5]], [[1]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                m.raw_features(bad)

    def test_invalid_fits_and_predictions(self):
        x = np.ones((2, 8))
        for counts in ([0, 0], [1, -1], [0.5, 1], [np.nan, 0], [np.inf, 1], [1]):
            with self.assertRaises(ValueError):
                m.fit(x, counts, [0.2, 0.3])
        for target in ([0, 0.1], [0.2, 1], [np.nan, 0.2], [0.2]):
            with self.assertRaises(ValueError):
                m.fit(x, [1, 1], target)
        for states in (x[:, :-1], x * np.nan, x[0]):
            with self.assertRaises(ValueError):
                m.fit(states, [1, 1], [0.2, 0.3])
            with self.assertRaises(ValueError):
                m.predict(states, np.ones(9))
        for theta in (np.ones(8), np.full(9, np.nan)):
            with self.assertRaises(ValueError):
                m.predict(x, theta)


if __name__ == "__main__":
    unittest.main()
