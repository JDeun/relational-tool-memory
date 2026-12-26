"""Synthetic checks of R8234 paired draws and the prior-reader action gate."""

import unittest

import numpy as np
from rtm_repair_memomentor_metrics import interference, metrics
from test_repair_memosplit_metrics import fixture


def _prior_failures(args, model, families, n):
    actions, target, keep, group = args[:4]
    actions[model, :, :, 1] = actions[model, :, :, 0]
    perfect = ((actions[model, ..., 0] == target) | ~keep[model]).all(axis=1)
    for group_id in families:
        rows = np.flatnonzero(perfect & (group == group_id))[:n]
        actions[model, rows, keep[model, rows].argmax(axis=1), 1] ^= 1


class TestMentorMetrics(unittest.TestCase):
    def test_higher_prior_threshold(self):
        args = fixture()
        _prior_failures(args, 0, range(7), 1)
        _prior_failures(args, 1, range(8), 1)
        score = metrics(*args)
        np.testing.assert_array_equal(score["delta"][:, 3] * 128, [7, 8])
        self.assertTrue((score["interval"][:, 3, 0] > 0).all())
        np.testing.assert_array_equal(score["improved"], True)
        np.testing.assert_array_equal(score["repair"], True)
        np.testing.assert_array_equal(score["internal"], [False, True])

    def test_prior_lower_bound_and_disabled_general(self):
        args = fixture()
        _prior_failures(args, 0, range(2), 4)
        args[5][1] = False
        score = metrics(*args)
        self.assertEqual(score["delta"][0, 3] * 128, 8)
        self.assertEqual(score["interval"][0, 3, 0], 0)
        np.testing.assert_array_equal(score["repair"], [True, False])
        np.testing.assert_array_equal(score["improved"], True)
        np.testing.assert_array_equal(score["internal"], False)

    def test_direct_reselection_and_separate_interference(self):
        args = fixture()
        score = metrics(*args)
        self.assertEqual(
            set(score),
            {
                "counts",
                "rows",
                "rescued",
                "lost",
                "disagreed",
                "fixedDirect",
                "harmedDirect",
                "delta",
                "interval",
                "improved",
                "repair",
                "internal",
            },
        )
        np.testing.assert_array_equal(score["delta"] * 8, [[2, 1, 4, 6, 3, 5, 4]] * 2)
        draw = np.random.default_rng(823004).integers(8, size=(4096, 2, 8))
        share = (draw % 2).mean(axis=(1, 2))
        best = 0.75 * np.maximum(share, 1 - share)
        bounds = np.percentile(0.875 - best, [2.5, 97.5])
        np.testing.assert_array_equal(score["interval"][:, 6], [bounds, bounds])
        np.testing.assert_array_equal(score["rescued"], 32)
        np.testing.assert_array_equal(score["lost"], 16)
        np.testing.assert_array_equal(score["fixedDirect"], 96)
        np.testing.assert_array_equal(score["harmedDirect"], 16)
        np.testing.assert_array_equal(score["disagreed"], 112)
        separate = interference(np.zeros((2, 120, 2), int), np.full((2, 120), 0.5))
        np.testing.assert_array_equal(separate["preserved"], False)
        np.testing.assert_array_equal(score["internal"], True)

    def test_exclusion_and_removal_controls(self):
        args = fixture()
        expected = metrics(*args)
        args[0][..., 10][~args[2]] ^= 1
        same = metrics(*args)
        for key in expected:
            np.testing.assert_array_equal(same[key], expected[key])
        for m, reader in enumerate((3, 4)):
            args[0][m, ..., reader] = args[0][m, ..., 0]
        np.testing.assert_array_equal(metrics(*args)["internal"], False)
        args[2][0, 0] = True
        with self.assertRaises(ValueError):
            metrics(*args)
