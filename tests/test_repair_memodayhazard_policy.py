"""Synthetic threshold, eligibility and tie checks for history-only carrier probes."""

import unittest

import numpy as np
from rtm_repair_memodayhazard_policy import masks


def _toy(counts, eligible=(True,) * 8):
    hist = np.minimum(np.asarray(counts)[:, None], np.arange(17)) % 2
    history = np.broadcast_to(hist, (2, 512, 8, 17)).copy()
    changes = np.zeros((2, 512, 8, 2), dtype=np.int64)
    changes[..., 0] = eligible
    return history, changes


class TestHistoryPolicy(unittest.TestCase):
    def test_distinct_thresholds(self):
        result = masks(*_toy([2, 0, 3, 1, 4, 1, 0, 2]))
        self.assertEqual(result.shape, (6, 2, 512, 8))
        self.assertEqual(result.dtype, np.bool_)
        np.testing.assert_array_equal(np.flatnonzero(result[0, 0, 0]), [2, 4])
        # At three switches the competitive posterior is just below .2.
        np.testing.assert_array_equal(np.flatnonzero(result[5, 0, 0]), [4])
        self.assertFalse(result[1].any())
        self.assertTrue((result.sum(axis=-1) <= 2).all())

    def test_priority_and_arrival_order(self):
        result = masks(*_toy([13, 15, 15, 15, 16, 12, 16, 1], [1, 1, 1, 1, 1, 1, 0, 1]))
        for arm in (0, 4, 5):
            np.testing.assert_array_equal(np.flatnonzero(result[arm, 0, 0]), [1, 4])
        # Reversing all old channel identities leaves the switch counts intact.
        h, c = _toy([0, 2, 2, 2, 2, 0, 0, 1])
        base = masks(h, c)
        np.testing.assert_array_equal(base, masks(1 - h, 1 - c))
        self.assertFalse(base[[0, 5]].any())
        np.testing.assert_array_equal(np.flatnonzero(base[4, 0, 0]), [1, 2])

    def test_no_or_one_useful(self):
        h, c = _toy([4] * 8, [False] * 8)
        c[:, 1, :, 0] = 1
        c[:, 1, :, 1] = 1
        c[:, 2, 6, 1] = 1
        result = masks(h, c)
        for arm in (0, 3, 4, 5):
            self.assertFalse(result[arm, :, :2].any())
            np.testing.assert_array_equal(np.flatnonzero(result[arm, 1, 2]), [6])
        self.assertTrue((result[2].sum(axis=-1) == 2).all())

    def test_random_orders_are_shared(self):
        priorities = np.random.default_rng(866402).random((2, 512, 8))
        h, c = _toy([1] * 8)
        c[..., ::2, 0] = 0
        result = masks(h, c)
        for i, j in ((0, 0), (0, 511), (1, 0), (1, 511)):
            ranked = sorted(range(8), key=priorities[i, j].__getitem__)
            self.assertEqual(set(np.flatnonzero(result[2, i, j])), set(ranked[:2]))
            self.assertEqual(
                set(np.flatnonzero(result[3, i, j])),
                set([k for k in ranked if k % 2][:2]),
            )
        c[..., 0] = 1
        result = masks(h, c)
        np.testing.assert_array_equal(result[2], result[3])

    def test_invalid_panel(self):
        h, c = _toy([3] * 8)
        for a, b in (
            (h[:1], c),
            (h, c[..., 0]),
            (h + 1, c),
            (h, c - 1),
            (h.astype(float), c),
        ):
            with self.assertRaises(ValueError):
                masks(a, b)
