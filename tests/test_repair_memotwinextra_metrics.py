"""Synthetic budgets with tied margins and repeated bilingual groups."""

import unittest

import numpy as np
from rtm_repair_memotwinextra_metrics import metrics, select


def fixture():
    group = np.arange(128) // 8
    gap = np.tile(np.arange(128)[:, None], (1, 4)).astype(float)
    one = np.zeros((128, 5), bool)
    return gap, one, one.copy(), group


def reference(gap, one, two, group):
    draws = np.random.default_rng(834404).integers(8, size=(4096, 8))
    families = np.stack([np.flatnonzero(group % 8 == j) for j in range(8)])
    rows = np.sort(families[draws].reshape(len(draws), 128), axis=1)

    def count(ix, method, column, sign=1):
        rank = np.lexsort((ix, sign * gap[ix, column]))
        return two[ix[rank[:32]], method].sum() + one[ix[rank[32:]], method].sum()

    values = []
    for ix in np.vstack((np.arange(128), rows)):
        values.append(
            [
                count(ix, 0, 0),
                (3 * one[ix, 0].sum() + two[ix, 0].sum()) / 4,
                count(ix, 0, 0, -1),
                *(count(ix, j + 1, j) for j in range(4)),
            ]
        )
    values = np.array(values)
    diff = (values[:, :1] - values[:, 1:]) / 128
    delta = np.column_stack((diff[:, :2], diff[:, 2:].min(axis=1)))
    return values[0], delta[0], np.percentile(delta[1:], [2.5, 97.5], axis=0).T


class TestTwinExtraMetrics(unittest.TestCase):
    def test_ties_and_order(self):
        gap, one, two, group = fixture()
        gap[:, 1] = gap[::-1, 1].copy()
        gap[:, 2] = 0
        gap[:, 3] = np.roll(gap[:, 0], 32)
        mask = select(gap)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, (128, 5))
        for j, first in enumerate((0, 96, 96, 0, 32)):
            np.testing.assert_array_equal(
                np.flatnonzero(mask[:, j]), np.arange(first, first + 32)
            )
        gap.fill(1)
        mask = select(gap)
        self.assertTrue(mask[:32].all())
        self.assertFalse(mask[32:].any())
        two[0] = True
        result = metrics(gap, one, two, group)
        self.assertEqual(result["counts"].dtype, np.float64)
        np.testing.assert_array_equal(result["counts"], [1, 0.25, 1, 1, 1, 1, 1])

    def test_reranks_copies_and_reselects_direct(self):
        rng = np.random.default_rng(1433)
        group = rng.permutation(128) // 8
        gap = rng.integers(5, size=(128, 4)).astype(float)
        one = rng.random((128, 5)) < 0.7
        two = rng.random((128, 5)) < 0.6
        result = metrics(gap, one, two, group)
        for key, expected in zip(
            ("counts", "delta", "interval"),
            reference(gap, one, two, group),
            strict=True,
        ):
            np.testing.assert_allclose(result[key], expected, atol=1e-12, rtol=0)

    def test_gain_and_equal_direct_control(self):
        gap, one, two, group = fixture()
        # Each bilingual family contributes exactly four beneficiaries.
        benefit = np.arange(128) % 4 == 0
        gap[:, 0] = ~benefit
        two[benefit, 0] = True
        result = metrics(gap, one, two, group)
        self.assertTrue(result["improved"])
        self.assertTrue(result["internal"])
        np.testing.assert_array_equal(result["counts"], [32, 8, 0, 0, 0, 0, 0])
        two[:, 4] = True
        result = metrics(gap, one, two, group)
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])
        self.assertEqual(result["delta"][2], 0)

    def test_uncertain_extra_gain(self):
        gap, one, two, group = fixture()
        gap[:, 0] = group % 8
        two[group % 8 == 0, 0] = True
        result = metrics(gap, one, two, group)
        self.assertTrue((result["delta"] > 0.02).all())
        self.assertEqual(result["interval"][0, 0], 0)
        self.assertFalse(result["improved"])
        self.assertFalse(result["internal"])

    def test_invalid_data(self):
        gap, one, two, group = fixture()
        for bad in (
            gap + np.nan,
            gap + np.inf,
            gap - 1,
            gap[:, :3],
            gap.astype(np.float32),
        ):
            with self.assertRaises(ValueError):
                select(bad)
            with self.assertRaises(ValueError):
                metrics(bad, one, two, group)
        for args in (
            (one.astype(int), two, group),
            (one, two[:120], group),
            (one, two, group % 8),
            (one, two, group.astype(float)),
        ):
            with self.assertRaises(ValueError):
                metrics(gap, *args)
