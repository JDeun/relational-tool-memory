"""Synthetic comparisons of marginal and complete seven-decision accuracy."""

import unittest

import numpy as np
from rtm_repair_memobitloss_metrics import metrics


def fixture():
    rng = np.random.default_rng(73)
    group = np.concatenate([rng.permutation(np.arange(256) % 16) for _ in range(32)])
    hit = np.zeros((2, 8192, 7, 3), bool)
    hit[0, ..., 0] = True
    return hit, group


class BitLossTest(unittest.TestCase):
    def test_distinct_optima_and_language_strata(self):
        hit, group = fixture()
        # Rule MAP gets half exactly right. Marginal MAP gets six in every case.
        hit[:, group < 8, :, 1] = True
        hit[:, :, :6, 2] = True
        z = metrics(hit, group, 821204)
        np.testing.assert_array_equal(
            z["rows"], [[57344, 28672, 49152], [0, 28672, 49152]]
        )
        np.testing.assert_array_equal(z["full"], [[8192, 4096, 0], [0, 4096, 0]])
        expected = np.array(
            [[5 / 14, 1 / 2, 1 / 7, 1 / 2], [5 / 14, 1 / 2, -6 / 7, -1 / 2]]
        )
        np.testing.assert_allclose(z["delta"], expected)
        for bound in range(2):
            np.testing.assert_allclose(z["interval"][..., bound], expected)

    def test_crossed_draws_reselect_direct_comparator(self):
        hit, group = fixture()
        same = (np.arange(8192) < 4096) == (group % 8 < 4)
        hit[:, same, :, 1] = True
        hit[:, ~same, :, 2] = True
        for seed in (821204, 821205):
            z = metrics(hit, group, seed)
            rng = np.random.default_rng(seed)
            s = (rng.integers(32, size=(4096, 32)) < 16).mean(axis=1)
            g = (rng.integers(8, size=(4096, 2, 8)) < 4).mean(axis=(1, 2))
            rule = s * g + (1 - s) * (1 - g)
            best = np.maximum(rule, 1 - rule)
            for model in range(2):
                advantage = (1 - model) - best
                draws = [1 - 2 * rule, 2 * rule - 1, advantage, advantage]
                ci = np.percentile(draws, [2.5, 97.5], axis=1).T
                np.testing.assert_allclose(z["interval"][model], ci)

    def test_bad_stream_composition_and_nonboolean_hits(self):
        hit, group = fixture()
        with self.assertRaisesRegex(ValueError, "Boolean"):
            metrics(hit.astype(np.int8), group, 821204)
        idx = 256 + np.flatnonzero(group[256:512] != group[0])[0]
        group[0], group[idx] = group[idx], group[0]
        with self.assertRaisesRegex(ValueError, "cell"):
            metrics(hit, group, 821204)
