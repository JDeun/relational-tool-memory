"""Synthetic tests of strict joint update comparisons and balanced schedules."""

import unittest

import numpy as np
import rtm_repair_memodaydory_refresh_block as block


class CompactUpdates(unittest.TestCase):
    def test_balanced_and_strict(self):
        order = np.array(block.ORDERS * 2)
        for k in range(3):
            np.testing.assert_array_equal(np.bincount(order[:, k]), [4, 4, 4])
        init = np.tile(np.array([10, 9, 12], np.int64), (12, 1))
        ns = np.ones((12, 3, 24, 3), np.int64)
        ns[:, :2] = 2
        storage = np.full((3, 2), 7, np.int64)
        stats = block.costs(init, ns, storage)
        self.assertTrue(stats["faster"])
        self.assertFalse(stats["smaller"])
        self.assertEqual(
            stats["breakEven"]["inverse"]["delete"], {"edits": 3, "wins": 12}
        )
        self.assertEqual(
            stats["breakEven"]["reduced"]["delete"], {"edits": 4, "wins": 12}
        )
        storage[2, 1] = 6
        ns[:, 1, :, 2] = 1
        stats = block.costs(init, ns, storage)
        self.assertTrue(stats["smaller"])
        self.assertFalse(stats["faster"])
        self.assertIsNone(stats["breakEven"]["reduced"]["flip_first"]["edits"])
        with self.assertRaises(ValueError):
            block.costs(init, ns[:8], storage)

    def test_distinct_labels(self):
        rng = np.random.default_rng(97466)
        x = rng.normal(size=(6, 8)), rng.normal(size=(12, 4))
        y = rng.choice([-1.0, 1.0], 6), rng.choice([-1.0, 1.0], 12)
        labels = np.arange(6) % 3
        groups = labels, np.repeat(labels, 2)
        for k in range(3):
            banks = block.build(x, y, groups, k)
            for bank, a, b, idx in zip(banks, x, y, groups, strict=True):
                for i in range(3):
                    keep = idx != i
                    w = bank.edit(np.flatnonzero(~keep), None)
                    reference = np.linalg.solve(
                        a[keep].T @ a[keep] + np.eye(a.shape[1]), a[keep].T @ b[keep]
                    )
                    np.testing.assert_array_equal(w, reference.astype(np.float32))
