"""Synthetic symmetric endpoint features and whole-situation holdouts."""

import unittest

import numpy as np
from rtm_repair_memodaydory_recall_fit import audit, features, fit, verify


def example():
    rng = np.random.default_rng(3145)
    x = rng.normal(size=(12, 2, 5)).astype(np.float32)
    y = np.array([1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, -1], np.int8)
    group = np.tile(np.array([12, -5, 101], np.int64), 4)
    return x, y, group


class RecallFit(unittest.TestCase):
    def test_symmetric_features_and_floor(self):
        x = np.array(
            [
                [[3, 0], [0, 4]],
                [[2, -1], [-2, 1]],
                [[0, 0], [0, 0]],
                [[1e-15, 0], [0, 0]],
            ],
            np.float32,
        )
        tiny = float(x[3, 0, 0]) / 1e-12
        phi = features(x)
        self.assertEqual(phi.dtype, np.float64)
        np.testing.assert_allclose(
            phi,
            [
                [3 / 5, 4 / 5, 3 / 5, 4 / 5, 20 / 7, 1],
                [0, 0, 2 / np.sqrt(5), 1 / np.sqrt(5), 4, 1],
                [0, 0, 0, 0, 0, 1],
                [tiny, 0, tiny, 0, 4 * tiny, 1],
            ],
            rtol=1e-15,
            atol=0,
        )
        np.testing.assert_array_equal(phi, features(x[:, ::-1]))
        x[0] = np.finfo(np.float32).max
        self.assertTrue(np.isfinite(features(x)).all())

    def test_bias_is_penalized_and_corruption_rejected(self):
        x = np.zeros((3, 2, 1), np.float32)
        y = np.array([1, 1, -1], np.int8)
        weight = fit(x, y)
        self.assertEqual(weight.dtype, np.float32)
        np.testing.assert_array_equal(weight, [0, 0, 0, 0.25])
        self.assertIs(verify(x, y, weight), True)
        for j in range(len(weight)):
            bad = weight.copy()
            bad[j] = np.nextafter(bad[j], np.float32(1))
            with self.assertRaises(ValueError):
                verify(x, y, bad)

    def test_primal_crosscheck_flip_remove_restore(self):
        x, y, _ = example()
        original_x, original_y = x.copy(), y.copy()
        phi = features(x)
        expected = np.linalg.solve(np.eye(phi.shape[1]) + phi.T @ phi, phi.T @ y)
        weight = fit(x, y)
        np.testing.assert_array_equal(weight, expected.astype(np.float32))
        self.assertTrue(verify(x, y, weight))
        np.testing.assert_array_equal(fit(x[:, ::-1], -y), -weight)
        for changed_x, changed_y in ((x[1:], y[1:]), (x, -y)):
            self.assertTrue(verify(changed_x, changed_y, fit(changed_x, changed_y)))
            with self.assertRaises(ValueError):
                verify(changed_x, changed_y, weight)
        np.testing.assert_array_equal(fit(x, y), weight)
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(y, original_y)

    def test_interleaved_holdouts_and_unthresholded_abstentions(self):
        x, y, group = example()
        x.fill(0)
        y.fill(1)
        y[group == -5] = [-1, -1, -1, 1]
        scores = audit(x, y, group)
        self.assertEqual(scores.dtype, np.float64)
        # In the bias-only fits, retain 2/9 even though it is below 0.25.
        expected = (
            np.where(group == -5, 8 / 9, 2 / 9).astype(np.float32).astype(np.float64)
        )
        np.testing.assert_array_equal(scores, expected)
        held = group == 12
        flipped = y.copy()
        flipped[held] *= -1
        updated = audit(x, flipped, group)
        np.testing.assert_array_equal(updated[held], scores[held])
        self.assertTrue((updated[~held] != scores[~held]).all())
        keep = group != 101
        np.testing.assert_array_equal(
            audit(x[keep], y[keep], group[keep]),
            np.where(group[keep] == 12, -2 / 5, 4 / 5).astype(np.float32),
        )
        np.testing.assert_array_equal(audit(x, y, group), scores)

    def test_holdout_fits_only_other_situations(self):
        x, y, group = example()
        scores = audit(x, y, group)
        for key in np.unique(group):
            held = group == key
            expected = features(x[held]) @ fit(x[~held], y[~held]).astype(np.float64)
            np.testing.assert_allclose(scores[held], expected, rtol=1e-14, atol=1e-14)

    def test_bad_inputs(self):
        x, y, group = example()
        weight = fit(x, y)
        for bad in (
            None,
            x[:0],
            x[:, :, :0],
            x[:, 0],
            x[:, :1],
            x.astype(float),
            x * np.nan,
        ):
            with self.assertRaises(ValueError):
                features(bad)
        for bad in (None, y[:, None], y[:-1], y.astype(np.int64), y * 0, y * 2):
            with self.assertRaises(ValueError):
                fit(x, bad)
        for bad in (
            None,
            weight[:-1],
            weight[:, None],
            weight.astype(float),
            weight * np.nan,
        ):
            with self.assertRaises(ValueError):
                verify(x, y, bad)
        for bad in (
            None,
            group[:-1],
            group[:, None],
            group.astype(np.int32),
            np.arange(12, dtype=np.int64),
        ):
            with self.assertRaises(ValueError):
                audit(x, y, bad)
        with self.assertRaises(ValueError):
            audit(x[:4], y[:4], np.zeros(4, np.int64))
