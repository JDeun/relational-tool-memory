"""Synthetic paired comparisons for the historical vs current audit."""

import unittest

import numpy as np
from rtm_repair_memoauditwhich_metrics import metrics


def _examples():
    rng = np.random.default_rng(912)
    ix = rng.permutation(128)
    group = ix // 8
    target = rng.integers(2, size=(128, 8))
    keep = np.arange(8) != rng.integers(8, size=(2, 128, 1))
    return ix % 8, target, keep, group


def _actions(wins, target, keep):
    # Every diagnostic carries a wrong prediction. Each losing profile also
    # makes exactly one mistake on one of the seven remaining rows.
    correct = np.broadcast_to(
        target[None, None, :, :, None, None], (2, 2, 128, 8, 3, 26)
    )
    first = np.arange(8) == keep.argmax(axis=2, keepdims=True)
    error = ~keep[None, ..., None, None] | (
        first[None, ..., None, None] & ~wins[:, :, :, None]
    )
    return correct.astype(bool) ^ error


class AuditWhichTest(unittest.TestCase):
    def test_paired_mixture_and_thresholds(self):
        within, target, keep, group = _examples()
        n = np.zeros((2, 2, 3, 26), np.int64)
        n[:, 0, :, 0] = [[8, 7, 4], [6, 5, 4]]
        n[:, 1, :, 0] = [[6, 6, 2], [6, 6, 2]]
        n[:, :, :, 1] = 8
        n[:, 0, 0, 2] = [7, 0]
        n[:, 0, 2, 25] = [1, 8]
        wins = within[None, None, :, None, None] < n[:, :, None]
        actions = _actions(wins, target, keep)
        z = metrics(actions, target, keep, group)
        self.assertEqual(
            set(z), {"counts", "rate", "delta", "interval", "useful", "internal"}
        )
        np.testing.assert_array_equal(z["counts"], 16 * n)
        for j, e in enumerate((0.1, 0.5, 0.9)):
            np.testing.assert_allclose(z["rate"][j], ((1 - e) * n[0] + e * n[1]) / 8)
        expected = (
            np.array(
                [
                    [[1, 3.8, 1.5], [0, 4, 6]],
                    [[1, 3, 2.5], [0, 4, 6]],
                    [[1, 2.2, -1.1], [0, 4, 6]],
                ]
            )
            / 8
        )
        np.testing.assert_allclose(z["delta"], expected)
        np.testing.assert_allclose(
            z["interval"], np.repeat(expected[..., None], 2, axis=-1)
        )
        np.testing.assert_array_equal(z["useful"], [[True, False]] * 3)
        np.testing.assert_array_equal(
            z["internal"], [[True, False], [True, False], [False, False]]
        )

    def test_direct_reselected_per_draw_and_stratified_language(self):
        _, target, keep, group = _examples()
        wins = np.zeros((2, 2, 128, 3, 26), bool)
        wins[:, :, :, 0, 0] = True
        wins[:, :, :, 1, 0] = group < 8
        wins[:, :, :, 2, 0] = group >= 8
        wins[:, :, :, 1, 2] = group % 8 < 4
        wins[:, :, :, 2, 25] = group % 8 >= 4
        z = metrics(_actions(wins, target, keep), target, keep, group)
        np.testing.assert_array_equal(z["delta"], 0.5)
        np.testing.assert_array_equal(z["interval"][..., :2, :], 0.5)
        draw = np.random.default_rng(826604).integers(8, size=(4096, 2, 8))
        first = (draw < 4).mean(axis=(1, 2))
        best = np.maximum(first, 1 - first)
        bounds = np.percentile(1 - best, [2.5, 97.5])
        self.assertLess(bounds[0], 0.5)
        np.testing.assert_allclose(z["interval"][..., 2, :], np.tile(bounds, (3, 2, 1)))

    def test_input_guards(self):
        _, target, keep, group = _examples()
        actions = np.zeros((2, 2, 128, 8, 3, 26), bool)
        for args in (
            (actions[..., :-1], target, keep, group),
            (actions.astype(int), target, keep, group),
            (actions, target + 1, keep, group),
            (actions, target.astype(float), keep, group),
            (actions, target, ~keep, group),
            (actions, target, keep.astype(int), group),
            (actions, target, keep, group // 2),
            (actions, target, keep, group.astype(float)),
        ):
            with self.assertRaises(ValueError):
                metrics(*args)
