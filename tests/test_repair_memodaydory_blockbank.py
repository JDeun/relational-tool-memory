"""Synthetic fresh fits and array ownership checks for grouped ridge edits."""

import itertools
import unittest
import weakref

import numpy as np
from rtm_repair_memodaydory_blockbank import BlockBank


def toy(d=13):
    rng = np.random.default_rng(503)
    groups = np.array([2, 0, 1, 0, 2, 1, 0, 2, 3], dtype=np.int64)
    x = rng.normal(size=(len(groups), d))
    x[4] = x[0]
    x[:, -1] = 1.0
    y = np.where(rng.random(len(x)) < 0.5, -1.0, 1.0)
    return x, y, groups


def fresh(x, y, rows, values):
    if values is None:
        x = np.delete(x, rows, axis=0)
        y = np.delete(y, rows)
    else:
        y = y.copy()
        y[rows] = values
    solved = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)
    return solved.astype(np.float32)


class BlockEdits(unittest.TestCase):
    def test_interleaved_groups_against_fresh_fits(self):
        for width in (3, 13):
            x, y, groups = toy(width)
            bank = BlockBank(x, y, groups)
            a0 = np.linalg.solve(x @ x.T + np.eye(len(x)), y)
            np.testing.assert_array_equal(bank.weight, (x.T @ a0).astype(np.float32))
            for g in np.unique(groups):
                rows = np.flatnonzero(groups == g)
                choices = itertools.product((-1.0, 1.0), repeat=len(rows))
                for labels in (None, *choices):
                    values = None if labels is None else np.array(labels)
                    expected = fresh(x, y, rows, values)
                    actual = bank.edit(rows, values)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=2e-6)

    def test_exact_empty_fit_and_late_rounding(self):
        x = np.ones((4, 1))
        y = np.ones(4)
        rows = np.arange(4, dtype=np.int64)
        bank = BlockBank(x, y, rows * 0)
        deleted = bank.edit(rows, None)
        self.assertEqual(deleted.dtype, np.float32)
        self.assertFalse(deleted.any())
        changed = bank.edit(rows, -y)
        np.testing.assert_array_equal(changed, -bank.weight)
        bank = BlockBank(x, y, rows % 2)
        # The original weight is 4/5. Rounding that first would leave a
        # nonzero residual around 1e-8 after exactly cancelling the response.
        result = bank.edit(rows[::2], np.array([-1.0, -1.0]))
        self.assertLess(abs(result[0]), 1e-14)

    def test_ownership_bytes_and_independent_returns(self):
        x, y, groups = toy()
        n, d = x.shape
        rows = np.flatnonzero(groups == 0)
        values = y[rows]
        deleted = fresh(x, y, rows, None)
        sizes = np.bincount(groups)
        bank = BlockBank(x, y, groups)
        arrays = [bank._y, bank._a0, bank._w]
        self.assertEqual(len(bank._blocks), len(sizes))
        for g, (ids, principal, response) in enumerate(bank._blocks):
            np.testing.assert_array_equal(ids, np.flatnonzero(groups == g))
            self.assertEqual(principal.shape, (len(ids), len(ids)))
            self.assertEqual(response.shape, (len(ids), d))
            arrays.extend((ids, principal, response))
        self.assertEqual(bank.bytes, 8 * (n * d + 3 * n + d + sum(sizes**2)))
        self.assertEqual(sum(a.nbytes for a in arrays), bank.bytes)
        for a in arrays:
            self.assertTrue(a.flags.owndata and a.flags.c_contiguous)
            self.assertFalse(a.flags.writeable)
            self.assertIsNone(a.base)
        refs = tuple(weakref.ref(a) for a in (x, y, groups))
        x.fill(0)
        y.fill(1)
        groups.fill(0)
        del x, y, groups
        self.assertTrue(all(ref() is None for ref in refs))
        before = [a.copy() for a in arrays]
        first = bank.weight
        unchanged = bank.edit(rows, values)
        self.assertFalse(np.shares_memory(first, unchanged))
        first.fill(0)
        np.testing.assert_array_equal(unchanged, bank.weight)
        changed = bank.edit(rows, -values)
        changed.fill(42)
        result = bank.edit(rows, None)
        np.testing.assert_allclose(result, deleted, atol=1e-7, rtol=2e-6)
        self.assertFalse(np.shares_memory(result, bank.edit(rows, None)))
        for a, old in zip(arrays, before, strict=True):
            np.testing.assert_array_equal(a, old)

    def test_invalid_groups_and_inputs(self):
        x, y, groups = toy()
        for bad in (
            groups + 1,
            groups * 2,
            groups - 1,
            groups[:, None],
            groups[:-1],
            groups.astype(np.int32),
            groups.tolist(),
            np.ma.masked_array(groups),
        ):
            with self.assertRaises(ValueError):
                BlockBank(x, y, bad)
        for bad in (x[:0], x[:, :0], x * np.nan, x.astype(np.float32), x[:, ::-1]):
            with self.assertRaises(ValueError):
                BlockBank(bad, y, groups)
        for bad in (y * 0, y * 2, y * np.inf, y.astype(np.float32), y[:-1]):
            with self.assertRaises(ValueError):
                BlockBank(x, bad, groups)
        bank = BlockBank(x, y, groups)
        rows = np.flatnonzero(groups == 0)
        for bad in (
            rows[:0],
            rows[:1],
            rows[::-1],
            rows * 0,
            rows.astype(np.int32),
            rows[:, None],
            np.flatnonzero(groups < 2),
            np.array([1, 2, 3]),
            np.arange(len(groups)),
            np.array([-1]),
            np.array([len(groups)]),
        ):
            for values in (None, np.ones(len(bad))):
                with self.assertRaises(ValueError):
                    bank.edit(bad, values)
        vals = y[rows]
        for bad in (
            vals[:-1],
            vals * 0,
            vals * np.nan,
            vals[:, None],
            vals.astype(int),
        ):
            with self.assertRaises(ValueError):
                bank.edit(rows, bad)
