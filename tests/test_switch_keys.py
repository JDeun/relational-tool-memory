import unittest

import numpy as np
from switch_keys import desired, fit_keys


class SwitchKeysTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(490701001)

    def test_slot_order_and_marginals(self):
        p = desired()
        self.assertEqual(p.shape, (8, 4))
        self.assertEqual(p.dtype, np.float64)
        for i, row in enumerate(p):
            red = 0.9 if i < 4 else 0.1
            long = (2 * (i % 4) + 1) / 8
            self.assertAlmostEqual(row.sum(), 1)
            self.assertAlmostEqual(row[0] + row[1], red)
            self.assertAlmostEqual(row[1] / red, long)
            self.assertAlmostEqual(row[3] / (1 - red), long)

    def test_exact_augmented_attention(self):
        q = self.rng.normal(size=(8, 6, 23)).astype(np.float32)
        old = self.rng.normal(size=(8, 6, 7))
        z = np.log(np.exp(old).sum(-1))
        scale = 1.0 / np.sqrt(23)
        keys = fit_keys(q, z, 2, scale)
        self.assertEqual(keys.dtype, np.float64)
        self.assertEqual(keys.shape, (3, 4, 23))
        for i in range(8):
            for h in range(6):
                logits = scale * (keys[h // 2] @ q[i, h])
                mass = np.exp(np.concatenate((old[i, h], logits)))
                prob = mass / mass.sum()
                np.testing.assert_allclose(prob[-4:], desired()[i] / 5, atol=1e-12)
                self.assertAlmostEqual(prob[:-4].sum(), 0.8)

    def test_conflicting_repeated_queries_minimum_norm(self):
        # All rows use coordinate 2 only. The logit is the mean target.
        q = np.zeros((8, 4, 5))
        q[:, :, 2] = 2
        z = self.rng.normal(size=(8, 4))
        keys = fit_keys(q, z, np.int64(2), 0.25)
        for k in range(2):
            target = z[:, 2 * k : 2 * k + 2, None] + np.log(desired()[:, None, :] / 4)
            expected = np.zeros((4, 5))
            expected[:, 2] = 2 * target.mean(axis=(0, 1))
            np.testing.assert_allclose(keys[k], expected, atol=1e-12)
            self.assertGreater(np.linalg.norm(target - keys[k, :, 2] / 2), 0)
        np.testing.assert_array_equal(fit_keys(q * 0, z, 2, 1), np.zeros_like(keys))

    def test_overdetermined_stationarity_and_cutoff(self):
        q = self.rng.normal(size=(8, 3, 6))
        z = self.rng.normal(size=(8, 3))
        keys = fit_keys(q, z, 3, 0.4)
        a = 0.4 * q.reshape(-1, 6)
        expected = (z[:, :, None] + np.log(desired()[:, None, :] / 4)).reshape(-1, 4)
        residual = a @ keys[0].T - expected
        np.testing.assert_allclose(a.T @ residual, 0, atol=1e-12)
        thin = np.eye(8)[:, None, :]
        thin[7, 0, 7] = 1e-11
        fit = fit_keys(thin, np.zeros((8, 1)), 1, 1)
        np.testing.assert_array_equal(fit[0, :, 7], 0)
        np.testing.assert_allclose(fit[0, :, :7], np.log(desired()[:7].T / 4))

    def test_invalid_shapes_and_values(self):
        q = np.ones((8, 2, 4))
        z = np.ones((8, 2))
        for args in (
            (q[1:], z, 2, 1),
            (q, z[:, :1], 2, 1),
            (q, z, 3, 1),
            (q, z, 0, 1),
            (q, z, True, 1),
            (q, z, 2, np.nan),
            (q, z, 2, 0),
            (q, z, 2, [1]),
            (q * np.inf, z, 2, 1),
            (q, z * np.nan, 2, 1),
        ):
            with self.assertRaises(ValueError):
                fit_keys(*args)
