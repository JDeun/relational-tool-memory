import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_state_ridge as ridge
import rtm_carry_online_budget_confirmation_source_whitening as m


class Whitening(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5663)
        self.x = rng.normal(size=(2673, 8)) * np.linspace(0.2, 2, 8) + 0.4
        self.pairs = rng.integers([0, 0], [70, 257], size=(64, 128, 2))
        self.rates = np.tile([0.125, 0.55], (64, 1))
        self.rates[7] = [0.12, 0.23]

    def test_projection_and_fit_against_svd_and_augmented_regression(self):
        theta, projection, values = m.fit(self.x, self.pairs, self.rates)
        self.assertEqual(theta.shape, (64, 9))
        self.assertEqual(projection.shape, (64, 9, 3))
        self.assertEqual(values.shape, (64, 8))
        self.assertTrue((np.diff(values, axis=1) <= 0).all())
        forecast = ridge.predict(self.x, theta)
        aug = np.column_stack((self.x, np.ones(len(self.x))))
        for i in (0, 7, 63):
            rows, bits = self.pairs[i].T
            low, high = self.rates[i]
            z = (bits / 256 - (high + low) / 2) / (high - low)
            sample = self.x[rows]
            centered = (self.x - sample.mean(0)) / sample.std(0)
            _, s, vt = np.linalg.svd(centered[rows], full_matrices=False)
            np.testing.assert_allclose(values[i], s**2 / 128, atol=1e-13, rtol=0)
            for row in vt[:3]:
                if row[np.abs(row).argmax()] < 0:
                    row *= -1
            design = (centered @ vt[:3].T) * np.sqrt(128 / 3) / s[:3]
            np.testing.assert_allclose(aug @ projection[i], design, atol=1e-12, rtol=0)
            w = np.linalg.lstsq(
                np.vstack((design[rows], 4 * np.eye(3))),
                np.r_[z - z.mean(), np.zeros(3)],
                rcond=None,
            )[0]
            expected = 0.5 + design @ w
            np.testing.assert_allclose(aug @ theta[i], expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                forecast[i], expected.clip(0, 1), atol=1e-12, rtol=0
            )

    def test_sample_only_rank_and_recovery(self):
        self.x[:70, 3:] = 0.1
        self.pairs[0, :, 0] = 1
        self.pairs[1, :, 0] %= 2
        self.pairs[2, :, 0] %= 3
        self.rates[4] = [0.5, 0.5]
        with np.errstate(all="raise"):
            theta, projection, values = m.fit(self.x, self.pairs, self.rates)
        np.testing.assert_array_equal(projection[:, 3:8], 0)
        np.testing.assert_array_equal(theta[[0, 4], :8], 0)
        np.testing.assert_array_equal(theta[[0, 4], 8], 0.5)
        aug = np.column_stack((self.x, np.ones(len(self.x))))
        for i in range(4):
            self.assertEqual(np.sum(values[i] > 1e-10), i)
            np.testing.assert_array_equal(projection[i, :, i:], 0)
            rows = self.pairs[i, :, 0]
            scores = aug[rows] @ projection[i]
            np.testing.assert_allclose(scores.mean(0), 0, atol=1e-13)
            np.testing.assert_allclose(
                scores.T @ scores / 128,
                np.diag(np.arange(3) < i) / 3,
                atol=1e-13,
                rtol=0,
            )
        sample = self.x[rows, :3]
        w = np.linalg.lstsq(scores, sample - sample.mean(0), rcond=None)[0]
        np.testing.assert_allclose(
            aug @ projection[3] @ w + sample.mean(0), self.x[:, :3], atol=1e-12, rtol=0
        )
        self.x[70:] *= 1e140
        for before, after in zip(
            (theta, projection, values),
            m.fit(self.x, self.pairs, self.rates),
            strict=True,
        ):
            np.testing.assert_array_equal(before, after)

    def test_floor_threshold_and_constant_target(self):
        self.x[:] = 0
        self.x[:2, 0] = [-1e-14, 1e-14]
        self.x[2:4, 0] = [-2e-13, 2e-13]
        self.pairs[:, :, 0] = np.tile([0, 1], 64)
        self.pairs[1, :, 0] += 2
        self.pairs[1, :, 1] = 37
        theta, projection, values = m.fit(self.x, self.pairs, self.rates)
        np.testing.assert_allclose(values[:2, 0], [1e-12, 4e-10], atol=0, rtol=1e-13)
        np.testing.assert_array_equal(projection[0], 0)
        self.assertGreater(projection[1, 0, 0], 0)
        np.testing.assert_array_equal(theta[:, :8], 0)
        np.testing.assert_array_equal(theta[:, -1], 0.5)

    def test_invalid_inputs(self):
        for x in (self.x[:, :-1], self.x * np.nan):
            with self.assertRaises(ValueError):
                m.fit(x, self.pairs, self.rates)
        with self.assertRaises(ValueError):
            m.fit(self.x, self.pairs[:, :-1], self.rates)
        with self.assertRaises(ValueError):
            m.fit(self.x, self.pairs, self.rates[:, ::-1])


if __name__ == "__main__":
    unittest.main()
