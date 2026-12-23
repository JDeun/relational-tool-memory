"""Blind synthetic prompts and matched two-way resampling for R8523."""

import unittest

import numpy as np
from rtm_repair_memodaycontext_score import _rows, grade


def _fixture():
    text = [f"synthetic {i}" for i in range(256)]
    prompts = np.random.default_rng(851803).permutation(text)
    rows = _rows(prompts, text)
    # Rebuild labels by parsing the synthetic prompt instead of indexing rows.
    source = np.array([int(s.split()[-1]) for s in prompts])
    policy = ((source // 2) % 2) ^ (source % 2)
    days = np.arange(32) % 8
    candidates = np.stack((days, (days + 1) % 8), axis=1)
    truth = candidates[:, policy].T
    pred = np.broadcast_to((truth + 2) % 8, (2, 3, 13, 256, 32)).copy()
    pred[:, :, 0] = truth
    return pred, candidates, rows, truth


class ContextScoreTest(unittest.TestCase):
    def test_pairing_and_conditional_rates(self):
        pred, candidates, rows, truth = _fixture()
        # Seed 0 copies the archive only. Seed 1 gets the Korean policy backwards.
        pred[0, 0, 0] = candidates[:, 0]
        ko = rows[:, 1].ravel()
        pred[0, 1, 0, ko] = truth[rows[:, 1, :, ::-1].ravel()]
        pred[:, :, 12] = truth
        out = grade(pred, candidates, rows)
        np.testing.assert_array_equal(out["target"], truth)
        np.testing.assert_array_equal(out["counts"][0, 0, :, 0], [0, 4096, 4096, 0])
        np.testing.assert_array_equal(
            out["counts"][0, 1, :, 0], [2048, 4096, 2048, 2048]
        )
        np.testing.assert_allclose(out["rate"][0, :, 0], [0.5, 2 / 3, 5 / 6, 0.5])
        np.testing.assert_allclose(out["byLang"][0, :, 0, 0], [2 / 3, 1 / 3])
        np.testing.assert_array_equal(out["internal"], [True, True])
        np.testing.assert_array_equal(out["delta"][1], np.ones((2, 5)))
        np.testing.assert_array_equal(out["interval"][1], np.ones((2, 5, 2)))

    def test_direct_reselection_preserves_language_and_order_pairs(self):
        pred, candidates, rows, truth = _fixture()
        # Each direct reader is perfect in one half of a different cluster axis.
        families = rows[:16].ravel()
        pred[0, :, 2][:, families] = truth[families]
        pred[0, :, 8, :, :16] = truth[:, :16]
        pred[1, :, 10] = truth
        out = grade(pred, candidates, rows)
        draws = np.random.default_rng(852303).integers(32, size=(4096, 2, 32))
        gap = 1 - (draws < 16).mean(-1).max(-1)
        bounds = np.quantile(gap, (0.025, 0.975))
        for metric in (0, 1):
            np.testing.assert_allclose(out["interval"][0, metric, 1], bounds)
        np.testing.assert_array_equal(out["internal"], [True, False])
        self.assertFalse(out["passed"][1, 0, 3])
        self.assertEqual(out["delta"][0, 1, 1], 0.5)

    def test_positive_gap_requires_positive_lower_and_two_points(self):
        pred, candidates, rows, truth = _fixture()
        # Missing a whole family has a >2 point gap and zero bootstrap lower.
        pred[0, :, 1][:, rows[1:].ravel()] = truth[rows[1:].ravel()]
        # Each order misses one of the 128 destination/language/family groups.
        pred[1, :, 11] = truth
        for order, pair in enumerate(rows[:, 0, 0]):
            pred[1, :, 11][:, pair, order] = (truth[pair, order] + 2) % 8
        out = grade(pred, candidates, rows)
        self.assertEqual(out["delta"][0, 0, 0], 1 / 32)
        self.assertEqual(out["interval"][0, 0, 0, 0], 0)
        self.assertEqual(out["delta"][1, 1, 4], 1 / 128)
        np.testing.assert_array_equal(out["internal"], [False, False])

    def test_reject_invalid_days_duplicates_and_rows(self):
        pred, candidates, rows, _ = _fixture()
        with self.assertRaises(ValueError):
            grade(pred, candidates[:, [0, 0]], rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates, rows % 255)
        pred[0, 0, 0, 0, 0] = 8
        with self.assertRaises(ValueError):
            grade(pred, candidates, rows)


if __name__ == "__main__":
    unittest.main()
