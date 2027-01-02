"""Synthetic complete-group edits against freshly solved unit ridge fits."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_reducedbank import ReducedBank


def example():
    rng = np.random.default_rng(6426)
    x = rng.normal(size=(9, 53)) / 8
    y = rng.choice([-1.0, 1.0], len(x))
    groups = np.array([2, 1, 0, 2, 1, 1, 0, 2, 2], np.int64)
    return x, y, groups


def fresh(x, y):
    gram = np.eye(len(y)) + x @ x.T
    return (x.T @ np.linalg.solve(gram, y)).astype(np.float32)


class ReducedBankCheck(unittest.TestCase):
    def test_interleaved_groups_relabel_delete_restore(self):
        x, y, groups = example()
        bank = ReducedBank(x, y, groups)
        original = fresh(x, y)
        np.testing.assert_array_equal(bank.weight, original)
        for key in (2, 0, 1, 2):
            rows = np.flatnonzero(groups == key)
            keep = groups != key
            changed = y.copy()
            changed[rows] *= -1
            with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solver:
                relabeled = bank.edit(rows, changed[rows])
                solver.assert_not_called()
                removed = bank.edit(rows, None)
                solver.assert_called_once()
                self.assertEqual(solver.call_args.args[0].shape, (len(rows), len(rows)))
            np.testing.assert_array_equal(relabeled, fresh(x, changed))
            np.testing.assert_array_equal(removed, fresh(x[keep], y[keep]))
            restored = bank.edit(rows, y[rows])
            np.testing.assert_array_equal(restored, original)
            restored.fill(0)
            np.testing.assert_array_equal(bank.weight, original)

    def test_all_removed_and_repeated_design(self):
        x = np.ones((4, 1), np.float64)
        y = np.array([1.0, 1.0, 1.0, -1.0])
        bank = ReducedBank(x, y, np.zeros(4, np.int64))
        rows = np.arange(4, dtype=np.int64)
        np.testing.assert_array_equal(bank.edit(rows, None), np.zeros(1, np.float32))
        np.testing.assert_array_equal(bank.edit(rows, -y), fresh(x, -y))
        np.testing.assert_array_equal(bank.weight, fresh(x, y))

    def test_retained_payload_and_ownership(self):
        x, y, groups = example()
        n, d = x.shape
        bank = ReducedBank(x, y, groups)
        self.assertEqual(bank.bytes, 8 * (n * d + n + n + n * n) + 4 * d)
        self.assertEqual(bank.weight.dtype, np.float32)
        self.assertFalse(bank.weight.flags.writeable)
        self.assertFalse(hasattr(bank, "__dict__"))
        arrays = [getattr(bank, k) for k in bank.__slots__]
        self.assertEqual(len(arrays), 5)
        self.assertTrue(all(a.flags.owndata and not a.flags.writeable for a in arrays))
        self.assertEqual(sum(a.nbytes for a in arrays), bank.bytes)
        rows = np.flatnonzero(groups == 1)
        expected = fresh(x[groups != 1], y[groups != 1])
        x.fill(0)
        groups.fill(0)
        y.fill(0)
        np.testing.assert_array_equal(bank.edit(rows, None), expected)

    def test_incomplete_duplicate_invalid_or_multiple_groups(self):
        x, y, g = example()
        bank = ReducedBank(x, y, g)
        rows = np.flatnonzero(g == 2)
        for invalid in (
            None,
            rows.tolist(),
            rows.astype(np.int32),
            rows[:, None],
            rows[:0],
            rows[:-1],
            rows[::-1],
            rows - 1,
            rows + 1,
            np.append(rows, rows[-1]),
            np.flatnonzero(g != 1),
            np.arange(len(g), dtype=np.int64),
        ):
            with self.assertRaises(ValueError):
                bank.edit(invalid, None)
        for invalid in (
            y,
            y[rows] * 0,
            y[rows] * np.nan,
            y[rows].astype(np.float32),
            y[rows, None],
        ):
            with self.assertRaises(ValueError):
                bank.edit(rows, invalid)

    def test_invalid_design_labels_and_group_ids(self):
        x, y, g = example()
        for bad in (
            x[:0],
            x[:, :0],
            x.astype(np.float32),
            np.asfortranarray(x),
            x * np.nan,
            np.ma.array(x),
        ):
            with self.assertRaises(ValueError):
                ReducedBank(bad, y, g)
        for bad in (
            y[:-1],
            y[:, None],
            y.astype(np.int8),
            y * 2,
            y * np.nan,
            np.ma.array(y),
        ):
            with self.assertRaises(ValueError):
                ReducedBank(x, bad, g)
        for bad in (
            g[:-1],
            g[:, None],
            g.astype(np.int32),
            g - 1,
            g + 1,
            g * 2,
            np.ma.array(g),
        ):
            with self.assertRaises(ValueError):
                ReducedBank(x, y, bad)
