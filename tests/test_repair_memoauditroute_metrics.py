"""Synthetic crossed reliability-stream and condition-family bootstrap tests."""

import unittest

import numpy as np
from rtm_repair_memoauditroute_metrics import metrics


def fixture():
    rng = np.random.default_rng(125)
    group = np.concatenate([rng.permutation(np.arange(256) % 16) for _ in range(32)])
    hits = np.zeros((2, 8192, 5, 26), np.uint8)
    hits[..., 0] = [7, 6, 4, 5, 3]
    hits[:, :, 0, 1] = 2
    hits[:, :, 1:, 1] = 7
    # Competing direct methods specialize in complementary off-diagonal
    # blocks. Their best strategy differs across crossed draws.
    same = (np.arange(8192) < 4096) == (group % 8 < 4)
    hits[:, same, 0, 2] = 7
    hits[:, ~same, 4, 25] = 7
    return hits, group


class AuditRouteTest(unittest.TestCase):
    def test_cross_weights_and_paired_reselection(self):
        hits, group = fixture()
        for seed in (819704, 819705):
            z = metrics(hits, group, seed)
            np.testing.assert_array_equal(z["counts"], hits.sum(axis=1))
            np.testing.assert_allclose(
                z["delta"], np.tile(np.array([1, 3, 2, 4, 5, 3.5]) / 7, (2, 1))
            )
            rng = np.random.default_rng(seed)
            s = (rng.integers(32, size=(4096, 32)) < 16).mean(axis=1)
            g = (rng.integers(8, size=(4096, 2, 8)) < 4).mean(axis=(1, 2))
            first = s * g + (1 - s) * (1 - g)
            ci = np.percentile(np.minimum(first, 1 - first), [2.5, 97.5])
            np.testing.assert_array_equal(z["interval"][:, 5], np.tile(ci, (2, 1)))
            np.testing.assert_array_equal(z["improved"], True)
            np.testing.assert_array_equal(z["internal"], True)

    def test_language_strata_and_independent_judgments(self):
        hits, group = fixture()
        hits[0, :, 1, 0] = 7
        hits[1, :, 0, 1] = 7
        hits[:, :, :, 2:] = 0
        hits[:, group < 8, 3, 10] = 7
        z = metrics(hits, group, 819704)
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["internal"], [True, False])
        np.testing.assert_array_equal(z["interval"][:, 5], 0.5)

    def test_distinct_thresholds_and_positive_lower_bound(self):
        hits, group = fixture()
        # Losing one answer per cell is 1/112, between 0.5 and 1 percentage point.
        first = np.unique((np.arange(8192) // 256) * 16 + group, return_index=True)[1]
        for m, route in enumerate((2, 3)):
            hits[m, :, route, 0] = 7
            hits[m, first, route, 0] = 6
        # Losing only in one stream or family passes the point threshold but
        # the missing cluster is frequently absent in a resample.
        hits[:, :, 0, 1] = 7
        hits[0, :256, 0, 1] = 0
        hits[1, group == 0, 0, 1] = 0
        z = metrics(hits, group, 819704)
        np.testing.assert_array_equal(z["improved"], [False, True])
        self.assertTrue((z["delta"][:, 4] > 0.01).all())
        np.testing.assert_array_equal(z["interval"][:, 4, 0], 0)
        np.testing.assert_array_equal(z["internal"], False)

    def test_preserve_global_counts_but_break_one_stream(self):
        hits, group = fixture()
        i = 256 + np.flatnonzero(group[256:512] != group[0])[0]
        group[0], group[i] = group[i], group[0]
        with self.assertRaisesRegex(ValueError, "stream"):
            metrics(hits, group, 819705)
        hits[1, 0, 4, 25] = 8
        with self.assertRaisesRegex(ValueError, "seven"):
            metrics(hits, group, 819705)
