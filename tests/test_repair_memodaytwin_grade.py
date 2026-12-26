"""Synthetic checks of canonical grouping and independent language resampling."""

import unittest

import numpy as np
import rtm_repair_memodaytwin_grade as grade


class TwinGradeTest(unittest.TestCase):
    def test_axes_and_independent_language_draws(self):
        truth = np.arange(256 * 32 * 4, dtype=np.int64).reshape(256, 32, 4) % 8
        pred = np.broadcast_to(truth, (2, 3, 11, 2, *truth.shape)).copy()
        # Losing complementary halves would give a constant gap if languages
        # incorrectly shared their sampled family IDs.
        notice = np.arange(256)
        miss = (notice < 128) ^ ((notice // 4) % 2 == 1)
        pred[:, :, 1, :, miss] ^= 1
        pred[1, :, 2, 0, (notice // 4) % 2 == 1] ^= 1
        pred[0, 2, 0, 1] ^= 1
        pred[1, 1, 10, 1, 255, 31, 3] ^= 1
        draws = np.random.default_rng(870903).integers(32, size=(4096, 2, 32))
        gap = ((draws[:, 0] < 16).sum(1) + (draws[:, 1] >= 16).sum(1)) / 64
        for fn in (grade.grade, grade.recount):
            out = fn(pred, truth)
            self.assertEqual(out["rate"].shape, (2, 2, 11))
            self.assertEqual(out["byLanguage"].shape, (2, 2, 2, 11))
            self.assertEqual(out["delta"].shape, (2, 2, 10))
            self.assertEqual(out["interval"].shape, (2, 2, 10, 2))
            self.assertEqual(out["rate"][0, 1, 0], 2 / 3)
            np.testing.assert_array_equal(out["rate"][..., 1], 0.5)
            np.testing.assert_array_equal(out["byLanguage"][1, 0, :, 2], [1, 0])
            self.assertAlmostEqual(out["delta"][0, 1, 1], -1 / 3)
            self.assertAlmostEqual(out["delta"][1, 1, 9], 1 / (3 * truth.size))
            np.testing.assert_array_equal(
                out["interval"][1, 0, 0], np.quantile(gap, [0.025, 0.975])
            )
            np.testing.assert_array_equal(out["interval"][1, 0, 1], [0.5, 0.5])

    def test_random_agreement(self):
        rng = np.random.default_rng(704)
        target = rng.integers(8, size=(256, 32, 4), dtype=np.int64)
        pred = rng.integers(8, size=(2, 3, 11, 2, *target.shape), dtype=np.int64)
        actual = grade.grade(pred, target)
        independent = grade.recount(pred, target)
        for key, value in actual.items():
            np.testing.assert_allclose(value, independent[key], atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            actual["rate"], (pred == target).mean(axis=(1, 4, 5, 6)).swapaxes(1, 2)
        )

    def test_invalid_input(self):
        shape = (2, 3, 11, 2, 256, 32, 4)
        target = np.zeros(shape[-3:], dtype=np.int64)
        pred = np.broadcast_to(target, shape)
        for fn in (grade.grade, grade.recount):
            for bad in (
                pred[0],
                np.broadcast_to(np.int32(0), shape),
                np.broadcast_to(8, shape),
            ):
                with self.assertRaises(ValueError):
                    fn(bad, target)
            for bad in (target[0], target.astype(np.float64), target - 1):
                with self.assertRaises(ValueError):
                    fn(pred, bad)
