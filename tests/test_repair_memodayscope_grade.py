"""Synthetic policy inversions, direct specialists and grouped uncertainty."""

import unittest

import numpy as np
from rtm_repair_memodayscope_grade import grade


def _fixture():
    permutation = np.random.default_rng(73).permutation(256)
    days = np.arange(32) % 8
    pairs = np.column_stack((days, (days + 3) % 8))
    # Policy zero keeps destination zero; policy one keeps destination one.
    source = np.tile([0, 1, 1, 0], 64)[permutation]
    truth = pairs[:, source].T
    pred = np.broadcast_to((truth + 1) % 8, (2, 3, 18, 256, 32)).copy()
    pred[:, :, 0] = truth
    return pred, pairs, permutation, truth


class ScopeGradeTest(unittest.TestCase):
    def test_same_destination_opposite_policies_and_denominators(self):
        pred, pairs, perm, truth = _fixture()
        pred[0, 0, 0] = pairs[:, 0]
        other = perm % 2 == 1
        korean = perm % 8 >= 4
        pred[0, 1, 0, other] = (truth[other] + 1) % 8
        pred[0, 2, 0, korean] = (truth[korean] + 1) % 8
        result = grade(pred, pairs, perm)
        np.testing.assert_array_equal(result["target"], truth, strict=True)
        np.testing.assert_allclose(result["rate"][0, :, 0], [0.5, 1 / 3])
        np.testing.assert_allclose(
            result["bySeed"][0, :, :, 0], [[0.5, 0], [0.5, 0.5], [0.5, 0.5]]
        )
        for key in ("byPolicy", "byLanguage"):
            np.testing.assert_allclose(result[key][0, :, 0], [2 / 3, 1 / 3])
        np.testing.assert_allclose(result["bySeed"].mean(axis=1), result["rate"])

    def test_per_metric_reselection_in_each_crossed_draw(self):
        pred, pairs, perm, truth = _fixture()
        # Direct readers specialize respectively in half the families, half
        # the orders, and one source with both sources for a quarter of families.
        pred[0, :, 3][:, perm < 128] = truth[perm < 128]
        pred[0, :, 10, :, :16] = truth[:, :16]
        pred[0, :, 7] = pairs[:, 0]
        pred[0, :, 7][:, perm < 64] = truth[perm < 64]
        result = grade(pred, pairs, perm)
        draw = np.random.default_rng(856803).integers(32, size=(4096, 2, 32))
        strongest = (draw < 16).mean(axis=2).max(axis=1)
        quarter = (draw[:, 0] < 8).mean(axis=1)
        overall = np.maximum(strongest, (1 + quarter) / 2)
        np.testing.assert_allclose(result["delta"][0, :, 2], [0.375, 0.5])
        for metric, best in enumerate((overall, strongest)):
            np.testing.assert_allclose(
                result["interval"][0, metric, 2], np.percentile(1 - best, [2.5, 97.5])
            )

    def test_controls_and_descriptive_arms(self):
        pred, pairs, perm, truth = _fixture()
        pred[:, :, 14:] = truth
        for count, arm in enumerate((1, 2, 8, 11, 12, 13), start=1):
            pred[0, :, arm, :, :count] = truth[:, :count]
        pred[1, :, 13] = truth
        result = grade(pred, pairs, perm)
        self.assertEqual(result["interval"].shape, (2, 2, 6, 2))
        for gap in result["delta"][0]:
            np.testing.assert_allclose(gap, 1 - np.arange(1, 7) / 32)
        np.testing.assert_array_equal(result["eligible"], [True, False])
        self.assertFalse(result["passed"][1, 1, 5])

    def test_requires_both_positive_lower_bound_and_two_points(self):
        pred, pairs, perm, truth = _fixture()
        pred[0, :, 11][:, perm >= 8] = truth[perm >= 8]
        pred[1, :, 12] = truth
        for order in range(32):
            mask = (perm // 8 == order) & (perm % 8 < 4) & (perm % 2 == 0)
            pred[1, :, 12][:, mask, order] = (truth[mask, order] + 1) % 8
        result = grade(pred, pairs, perm)
        self.assertEqual(result["delta"][0, 0, 3], 1 / 32)
        self.assertEqual(result["interval"][0, 0, 3, 0], 0)
        self.assertEqual(result["delta"][1, 1, 4], 1 / 128)
        self.assertGreater(result["interval"][1, 1, 4, 0], 0)
        np.testing.assert_array_equal(result["eligible"], [False, False])

    def test_bad_codes_and_permutations(self):
        pred, pairs, perm, _ = _fixture()
        for values in (
            (pred[:, :, :-1], pairs, perm),
            (pred, pairs[:, [1, 1]], perm),
            (pred, pairs - 1, perm),
            (pred, pairs, perm % 255),
            (pred, pairs, perm.astype(float)),
        ):
            with self.assertRaises(ValueError):
                grade(*values)
        pred[0, 1, 7, 4, 8] = 8
        with self.assertRaises(ValueError):
            grade(pred, pairs, perm)


if __name__ == "__main__":
    unittest.main()
