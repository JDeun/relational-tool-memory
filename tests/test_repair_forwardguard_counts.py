"""R7386. Synthetic checks on posterior thresholds and forward decision credit."""

import math
import unittest

import numpy as np
from rtm_repair_forwardguard_counts import recount


class ForwardGuardCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7386)
        self.index = rng.permutation(np.array(list(np.ndindex(8, 2, 8))))
        first = rng.choice([-1, 1], size=128)
        self.truth = np.stack((first, -first))
        self.raw = np.zeros((2, 4, 2, 128, 252), np.int8)
        self.raw[..., 0] = first
        for world in (0, 1):
            self.raw[:, world, :, :, 3] = self.truth[world]
            self.raw[:, :, world, :, 5] = self.truth[world]
            self.raw[:, :, world, :, 251] = self.truth[world]
        self.p = np.repeat([0.25, 0.5, 0.7, 0.95], 3)
        self.e = np.tile([0.05, 0.20, 0.35], 4)
        self.w = (1 - self.p) / 3

    def test_multinomial_reference_and_thresholds(self):
        p, e, w = self.p, self.e, self.w
        agree = p * (1 - e) + w * e
        conflict = p * e + w * (1 - e)
        law = np.stack(
            [
                math.comb(15, b)
                * math.comb(15 - b, s)
                * agree ** (15 - b - s)
                * conflict**b
                * (2 * w) ** s
                for b in range(16)
                for s in range(16 - b)
            ]
        )
        advantage = law @ (w * (1 - e) - p * e) / law.sum(1)
        for threshold in (0, 0.015, 0.25):
            result = recount(self.index, self.truth, self.raw, threshold)
            expected = advantage[:, None] > np.array([0, threshold]) + 1e-12
            np.testing.assert_array_equal(result["allow"], expected)
            np.testing.assert_allclose(
                result["risk"], law.T @ expected, rtol=0, atol=1e-12
            )

    def test_ideal_direct_scores_and_limits(self):
        result = recount(self.index, self.truth, self.raw, 0.015)
        groups = result["groups"]
        self.assertEqual(groups.shape, (2, 12, 8, 8))
        p, e, w = self.p, self.e, self.w
        fixed = p + 2 * w * (1 - e)
        updated = fixed[:, None] + result["risk"] * (w * (1 - e) - p * e)[:, None]
        expected = np.column_stack(
            (np.full(12, 0.5), p + w, 1 - e, fixed, updated, updated)
        )
        for model, tool in np.ndindex(2, 8):
            np.testing.assert_allclose(
                groups[model, :, tool], expected, rtol=0, atol=1e-12
            )
        np.testing.assert_allclose(result["bound"], updated[:, 0])
        np.testing.assert_allclose(result["known"], np.maximum(fixed, 1 - e))
        self.assertEqual(result["solo"].shape, ())
        self.assertAlmostEqual(float(result["solo"]), 61 / 75)
        self.assertLessEqual(result["solo"], result["bound"].mean())
        self.assertTrue((result["bound"] <= result["known"] + 1e-12).all())

    def test_slot_alignment_and_separate_model_predictions(self):
        self.raw[1, :, :, :, 3] *= np.where(self.index[:, 0] == 6, -1, 1)
        result = recount(self.index, self.truth, self.raw, 0.25)
        self.assertFalse(result["allow"][:, 1].any())
        groups = result["groups"]
        np.testing.assert_allclose(groups[..., 3], groups[..., 5])
        np.testing.assert_allclose(groups[1, :, 6, 4], 1 - result["bound"])
        np.testing.assert_allclose(groups[1, :, 7, 4], result["bound"])
        np.testing.assert_allclose(groups[1, :, 6, 6], result["bound"])
        np.testing.assert_allclose(groups[0, :, 6, 4], result["bound"])

    def test_invalid_threshold_and_layout(self):
        for t in (np.nan, -0.01, 0.251, [0.1]):
            with self.assertRaises(ValueError):
                recount(self.index, self.truth, self.raw, t)
        with self.assertRaises(ValueError):
            recount(self.index, self.truth, self.raw[..., :-1], 0)
