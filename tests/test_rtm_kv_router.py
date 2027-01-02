import unittest

import numpy as np
from rtm_kv_router import equivalent, fit, score


class KVRouterTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array(
            [
                [0.0, 0.2, 0.0, 0.9, 0.0, 0.0],
                [0.3, 2.0, 0.4, 0.6, 1.0, 1.0],
                [0.3, 2.0, 0.4, 0.6, 1.0, 0.0],
                [0.8, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.y = np.array([0.0, 2.0, 0.01, 0.3])

    def test_numerical_equivalence_and_batch_order(self):
        coef = fit(self.x, self.y)
        self.assertEqual(coef.shape, (9,))
        self.assertEqual(coef.dtype, np.float64)
        predicted = score(self.x, coef)
        self.assertEqual(predicted.dtype, np.float64)
        self.assertEqual(predicted.shape, (4,))
        self.assertTrue(np.isfinite(predicted).all())
        np.testing.assert_array_equal(predicted, equivalent(self.x, coef))
        np.testing.assert_array_equal(predicted[::-1], score(self.x[::-1], coef))
        self.assertGreater(predicted[1], predicted[2])

    def test_reverse_and_retrain(self):
        coef = fit(self.x, self.y)
        swapped = self.x.copy()
        swapped[:, 5] = self.x[:, 4] - self.x[:, 5]
        pred = score(self.x, coef, reverse=True)
        np.testing.assert_array_equal(pred, score(swapped, coef))
        np.testing.assert_array_equal(pred, score(self.x, coef)[[0, 2, 1, 3]])
        removed = fit(self.x, self.y, linked=False)
        self.assertEqual(removed.shape, (7,))
        np.testing.assert_array_equal(removed, fit(swapped, self.y, linked=False))
        base = score(self.x, removed, linked=False)
        self.assertEqual(base[1], base[2])
        np.testing.assert_array_equal(base, score(swapped, removed, linked=False))

    def test_unpenalized_intercept_and_singular_design(self):
        x = np.repeat(self.x[[1]], 5, axis=0)
        y = np.array([0.05, 0.2, 1.0, 2.0, 5.0])
        for linked in (False, True):
            coef = fit(x, y, linked=linked)
            self.assertAlmostEqual(coef[0], np.log(y + 1e-8).mean(), places=10)
            np.testing.assert_allclose(coef[1:], 0, atol=1e-10)

    def test_invalid(self):
        for column, bad in enumerate([-0.1, np.inf, -0.1, 1.1, 0.2, 1.0]):
            x = self.x.copy()
            x[0, column] = bad
            with self.assertRaises(ValueError):
                fit(x, self.y)
        for y in (self.y[:-1], -self.y, self.y[:, None], [0, 0, 0, np.nan]):
            with self.assertRaises(ValueError):
                fit(self.x, y)
        with self.assertRaises(ValueError):
            fit(self.x[:0], self.y[:0])
        with self.assertRaises(ValueError):
            score(self.x, np.zeros(7))
        with self.assertRaises(ValueError):
            equivalent(self.x, np.full(9, np.inf))
        with self.assertRaises(ValueError):
            score(self.x[:, :-1], np.zeros(9))
