"""Crossed synthetic policy prompts for joint-reader grading."""

import unittest

import numpy as np
from rtm_repair_memodaydual_score import _rows, grade


def _example():
    canonical = [f"notice {i}" for i in range(256)]
    prompts = np.random.default_rng(853203).permutation(canonical)
    rows = _rows(prompts, canonical)
    original = np.array([int(s.split()[-1]) for s in prompts])
    policy = ((original % 4) // 2) ^ (original % 2)
    days = np.arange(32) % 8
    candidates = np.stack((days, (days + 3) % 8), axis=1)
    target = candidates[:, policy].T
    pred = np.broadcast_to((target + 1) % 8, (2, 3, 19, 256, 32)).copy()
    pred[:, :, 13] = target
    return pred, candidates, rows, target


class DualScoreTest(unittest.TestCase):
    def test_language_pairing_and_scalar_comparison(self):
        pred, candidates, rows, target = _example()
        pred[0, :, 0] = candidates[:, 0]
        pred[0, :, 8] = candidates[:, 1]
        pred[1, 0, 13] = candidates[:, 0]
        ko = rows[:, 1].ravel()
        pred[1, 1, 13, ko] = (target[ko] + 1) % 8
        out = grade(pred, candidates, rows)
        np.testing.assert_array_equal(out["target"], target)
        np.testing.assert_array_equal(out["counts"][1, 0, :, 13], [0, 4096, 4096, 0])
        np.testing.assert_allclose(out["rate"][1, :, 13], [0.5, 2 / 3, 5 / 6, 0.5])
        np.testing.assert_allclose(out["byLang"][1, :, 0, 13], [2 / 3, 1 / 3])
        np.testing.assert_allclose(out["delta"][0, :, 0], [1, 0.5])
        np.testing.assert_array_equal(out["scalarDelta"], np.zeros((2, 2)))
        np.testing.assert_array_equal(out["internal"], [True, True])

    def test_direct_reselection_and_scalar_reselection_differ(self):
        pred, candidates, rows, target = _example()
        first = rows[:16].ravel()
        # A family specialist and an order specialist tie in the full sample.
        pred[:, :, 2][:, :, first] = target[first]
        pred[0, :, 15, :, :16] = target[:, :16]
        pred[1, :, 8, :, :16] = target[:, :16]
        out = grade(pred, candidates, rows)
        draws = np.random.default_rng(853703).integers(32, size=(4096, 2, 32))
        halves = (draws < 16).mean(axis=2)
        for metric in (0, 1):
            for model in (0, 1):
                np.testing.assert_allclose(
                    out["interval"][model, metric, 2],
                    np.quantile(1 - halves.max(1), (0.025, 0.975)),
                )
            np.testing.assert_allclose(
                out["scalarInterval"][0, metric],
                np.quantile(-halves[:, 0], (0.025, 0.975)),
            )
            np.testing.assert_allclose(
                out["scalarInterval"][1, metric],
                np.quantile(-halves.max(1), (0.025, 0.975)),
            )

    def test_seven_gates_and_positive_lower_bound(self):
        pred, candidates, rows, target = _example()
        # Each registered rival succeeds for a different number of orders.
        for i, arm in enumerate((0, 14, 15, 9, 16, 17, 18), start=1):
            pred[0, :, arm, :, :i] = target[:, :i]
        pred[0, :, 10:13] = target
        # Losing only one of 32 families fails the positive lower bound test.
        subset = rows[1:].ravel()
        pred[1, :, 18][:, subset] = target[subset]
        out = grade(pred, candidates, rows)
        for metric in (0, 1):
            np.testing.assert_allclose(
                out["delta"][0, metric], 1 - np.arange(1, 8) / 32
            )
        self.assertEqual(out["delta"][1, 0, 6], 1 / 32)
        self.assertEqual(out["interval"][1, 0, 6, 0], 0)
        np.testing.assert_array_equal(out["internal"], [True, False])

    def test_invalid_layout_and_old_shuffle(self):
        pred, candidates, rows, _ = _example()
        with self.assertRaises(ValueError):
            grade(pred[:, :, :18], candidates, rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates[:, [0, 0]], rows)
        with self.assertRaises(ValueError):
            grade(pred, candidates, rows % 255)
        with self.assertRaises(AssertionError):
            _rows(np.random.default_rng(852503).permutation(256), np.arange(256))


if __name__ == "__main__":
    unittest.main()
