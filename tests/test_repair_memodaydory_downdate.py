"""Toy primal reference and cache accounting for independent ridge edits."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_downdate import Bank


def toy(n=9, d=13):
    rng = np.random.default_rng(302)
    x = rng.normal(size=(n, d))
    x[:, -1] = 1.0
    if n > 1:
        x[0] = x[1]
    return x, np.where(np.arange(n) % 2 == 0, -1.0, 1.0)


def primal(x, y, rows, values):
    if values is None:
        x = np.delete(x, rows, axis=0)
        y = np.delete(y, rows)
    else:
        y = y.copy()
        y[rows] = values
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y).astype(np.float32)


class RidgeEdits(unittest.TestCase):
    def test_primal_equivalence_for_every_subset(self):
        for n, d in ((1, 1), (5, 3), (6, 19)):
            x, y = toy(n, d)
            banks = [Bank(x, y, method) for method in ("gram", "inverse")]
            for code in range(1 << n):
                rows = np.array(
                    [i for i in range(n) if code & (1 << i)], dtype=np.int64
                )
                for values in (None, y[rows], -y[rows], np.ones(len(rows))):
                    expected = primal(x, y, rows, values)
                    for bank in banks:
                        result = bank.edit(rows, values)
                        self.assertEqual(result.dtype, np.float32)
                        self.assertEqual(result.shape, (d,))
                        np.testing.assert_allclose(
                            result, expected, rtol=2e-6, atol=1e-7
                        )
                        if values is None and len(rows) == n:
                            self.assertFalse(result.any())

    def test_baseline_memory_and_ownership(self):
        for method in ("gram", "inverse"):
            x, y = toy()
            n, d = x.shape
            gram = x @ x.T + np.eye(n)
            expected = (x.T @ np.linalg.solve(gram, y)).astype(np.float32)
            bank = Bank(x, y, method)
            self.assertEqual(bank.bytes, 8 * (n * d + n * n + 2 * n) + 4 * d)
            arrays = [getattr(bank, name) for name in bank.__slots__]
            owned = [a for a in arrays if isinstance(a, np.ndarray)]
            self.assertEqual(len(owned), 5)
            self.assertEqual(sum(a.nbytes for a in owned), bank.bytes)
            for a in owned:
                self.assertTrue(a.flags.owndata)
                self.assertFalse(a.flags.writeable)
                self.assertFalse(np.shares_memory(a, x) or np.shares_memory(a, y))
            with self.assertRaises(ValueError):
                bank.weight[0] = 7
            snapshots = [a.copy() for a in owned]
            rows = np.arange(n, dtype=np.int64)[::2]
            values = y.copy()[::2]
            delete = primal(x, y, rows, None)
            relabel = primal(x, y, rows, -values)
            x.fill(0)
            y.fill(1)
            for result in (
                bank.edit(rows, values),
                bank.edit(rows[:0], None),
                bank.edit(rows[:0], values[:0]),
            ):
                np.testing.assert_array_equal(result, expected)
                self.assertFalse(np.shares_memory(result, bank.weight))
                result.fill(15)
            deleted = bank.edit(rows, None)
            revised = bank.edit(rows, -values)
            again = bank.edit(rows, None)
            self.assertFalse(np.shares_memory(again, deleted))
            np.testing.assert_allclose(revised, relabel, atol=1e-7, rtol=2e-6)
            np.testing.assert_allclose(deleted, delete, atol=1e-7, rtol=2e-6)
            np.testing.assert_array_equal(again, deleted)
            np.testing.assert_array_equal(bank.weight, expected)
            for a, before in zip(owned, snapshots, strict=True):
                np.testing.assert_array_equal(a, before)

    def test_observation_space_and_solve_sizes(self):
        x, y = toy(8, 35)
        rows = np.array([1, 4, 7])
        for method in ("gram", "inverse"):
            with patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
                bank = Bank(x, y, method)
                calls = [c.args[0].shape for c in solve.call_args_list]
                self.assertEqual(calls, [(8, 8)] * (1 if method == "gram" else 2))
                solve.reset_mock()
                bank.edit(rows, None)
                solve.assert_called_once()
                size = 5 if method == "gram" else 3
                self.assertEqual(solve.call_args.args[0].shape, (size, size))
                solve.reset_mock()
                bank.edit(rows, -y[rows])
                if method == "gram":
                    solve.assert_called_once()
                    self.assertEqual(solve.call_args.args[0].shape, (8, 8))
                else:
                    solve.assert_not_called()
                solve.reset_mock()
                bank.edit(rows, y[rows])
                bank.edit(np.arange(len(x)), None)
                solve.assert_not_called()

    def test_bad_inputs(self):
        x, y = toy()
        for bad in (
            x.tolist(),
            x[:0],
            x[:, :0],
            x[0],
            x.astype(np.float32),
            np.asfortranarray(x),
            x * np.nan,
            x * np.inf,
            np.ma.masked_array(x),
        ):
            with self.assertRaises(ValueError):
                Bank(bad, y, "gram")
        for bad in (y[:-1], y.tolist(), y[:, None], y * 0, y * np.nan, y.astype(int)):
            with self.assertRaises(ValueError):
                Bank(x, bad, "inverse")
        for bad in ("Gram", "dual", None):
            with self.assertRaises(ValueError):
                Bank(x, y, bad)
        bank = Bank(x, y, "inverse")
        rows = np.array([0, 2])
        for bad in (
            [0, 2],
            rows[:, None],
            rows.astype(np.int32),
            rows[::-1],
            rows - 1,
            rows + len(x) - 2,
            rows * 0,
            np.ma.masked_array(rows),
        ):
            with self.assertRaises(ValueError):
                bank.edit(bad, None)
        values = y[rows]
        for bad in (
            values[:1],
            values.astype(np.float32),
            values * 0,
            values * 2,
            values * np.nan,
            values * np.inf,
            values[:, None],
            values.tolist(),
        ):
            with self.assertRaises(ValueError):
                bank.edit(rows, bad)
