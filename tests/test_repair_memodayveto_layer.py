"""Synthetic checks of day-pair features, fitted optima and withheld inputs."""

import unittest

import numpy as np
from rtm_repair_memodayveto_layer import features, fit, predict


class ThirdReceiptGate(unittest.TestCase):
    def test_margins_coordinates_and_stability(self):
        two = np.array([[1, 4, 0, 2], [5, 5, -1, 0]])
        three = np.array([[0, -1, 1, 4], [1, 0, 1, 1]])
        x2 = np.arange(88, dtype=float).reshape(2, 4, 11)
        x3 = x2.copy()
        x3[:, 0, 3:] += np.arange(1, 9)
        x3[:, :, 2] += 0.25
        s = np.array([0.4, 0.9])
        result = features(two + 20000, three - 20000, x2, x3, s)
        self.assertEqual(result.shape, (2, 14))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(
            result[0],
            [
                2 / 3,
                5 / 6,
                np.exp(4) / np.exp(two[0]).sum(),
                np.exp(4) / np.exp(three[0]).sum(),
                11,
                33,
                12,
                34,
                13,
                35,
                13.25,
                35.25,
                np.sqrt(204 / 8),
                0.4,
            ],
        )
        np.testing.assert_array_equal(result[1, :2], 0)
        np.testing.assert_array_equal(result[1, 4:6], [44, 44])
        np.testing.assert_allclose(result, features(two, three, x2, x3, s))

    def test_unpenalized_intercept_and_zero_threshold(self):
        x = np.zeros((10, 14))
        w = fit(x, np.arange(10) < 8)
        np.testing.assert_allclose(w[:, 0], np.log(4))
        np.testing.assert_array_equal(w[:, 1:], 0)
        tied = fit(x, np.arange(10) < 5)
        np.testing.assert_array_equal(predict(x, tied), 0)

    def test_stationarity_mask_and_order(self):
        rng = np.random.default_rng(392)
        x = rng.random((570, 14))
        y = (x[:, 0] + x[:, 7] + rng.random(len(x)) > 2.1).astype(np.uint8)
        w = fit(x, y)
        self.assertEqual(w.shape, (3, 15))
        np.testing.assert_array_equal(w[1, 5:], 0)
        np.testing.assert_array_equal(w[2, 1:5], 0)
        scores = predict(x, w)
        self.assertEqual(scores.shape, (570, 3))
        for i, block in enumerate((slice(None), slice(0, 4), slice(4, None))):
            p = 1 / (1 + np.exp(-scores[:, i]))
            self.assertLess(abs((p - y).sum()), 1e-8)
            gradient = x[:, block].T @ (p - y) + w[i, 1:][block]
            np.testing.assert_allclose(gradient, 0, atol=1e-8, rtol=0)
        order = rng.permutation(len(x))
        np.testing.assert_allclose(w, fit(x[order], y[order]), atol=1e-8, rtol=0)
        masked = x.copy()
        masked[:, :4] += 1
        np.testing.assert_allclose(predict(masked, w)[:, 2], scores[:, 2])
        masked = x.copy()
        masked[:, 4:] += 1
        np.testing.assert_allclose(predict(masked, w)[:, 1], scores[:, 1])

    def test_directional_decisive_cases(self):
        # Old favors day zero, third favors day one. Correct decisions are
        # separable by both confidence and the revised relationship slot.
        repaired = np.arange(100) % 2 == 0
        two = np.zeros((len(repaired), 4))
        three = np.zeros_like(two)
        two[:, 0] = np.where(repaired, 0.1, 5)
        three[:, 1] = np.where(repaired, 5, 0.1)
        x2 = np.zeros((len(repaired), 4, 11))
        x3 = np.zeros_like(x2)
        x3[:, 0, 2] = ~repaired
        x3[:, 1, 2] = repaired
        x = features(two, three, x2, x3, np.zeros(len(two)))
        w = fit(x, repaired)
        scores = predict(x, w)
        np.testing.assert_array_equal(
            scores >= 0, np.broadcast_to(repaired[:, None], scores.shape)
        )
        self.assertLess(w[1, 1], 0)
        self.assertGreater(w[1, 2], 0)
        self.assertGreater(w[2, 12], 0)

    def test_malformed_or_one_class(self):
        x = np.zeros((4, 14))
        for y in ([0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 2], [0, 1]):
            with self.assertRaises(ValueError):
                fit(x, y)
        with self.assertRaises(ValueError):
            predict(x, np.zeros((3, 14)))
        a = np.zeros((4, 4))
        slots = np.zeros((4, 4, 11))
        for bad in (np.ones(4) * 1.1, np.full(4, np.nan), np.ones((4, 1))):
            with self.assertRaises(ValueError):
                features(a, a, slots, slots, bad)


if __name__ == "__main__":
    unittest.main()
