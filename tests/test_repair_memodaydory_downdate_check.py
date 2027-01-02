"""Synthetic ridge edits, independent SVD reference and FP32 boundaries."""

import unittest

import numpy as np
from rtm_repair_memodaydory_downdate_check import verify


def reference(x, y):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return vt.T @ ((s / (1 + s * s)) * (u.T @ y))


def example():
    rng = np.random.default_rng(813)
    x = rng.standard_normal((9, 257)) / 16
    x[1] = x[0]
    y = rng.choice([-1.0, 1.0], len(x))
    rows = np.array([0, 4, 7], np.int64)
    return x, y, rows


class DowndateCheck(unittest.TestCase):
    def test_remove_flip_and_restore(self):
        x, y, rows = example()
        before = x.copy(), y.copy(), rows.copy()
        changed = y.copy()
        changed[rows] *= -1
        for ids, labels, design, target in (
            (rows, None, np.delete(x, rows, axis=0), np.delete(y, rows)),
            (rows, changed[rows], x, changed),
            (rows, y[rows], x, y),
            (rows[:0], None, x, y),
            (rows[:0], y[:0], x, y),
        ):
            expected = reference(design, target)
            candidate = expected.astype(np.float32)
            saved = verify(x, y, ids, labels, candidate)
            self.assertEqual(saved["different"], 0)
            self.assertLess(saved["residual"], 1e-11)
            self.assertAlmostEqual(
                saved["maxError"], float(abs(expected - candidate).max()), delta=1e-13
            )
            candidate[11] += 1e-4
            with self.assertRaises(ValueError):
                verify(x, y, ids, labels, candidate)
        for arr, original in zip((x, y, rows), before, strict=True):
            np.testing.assert_array_equal(arr, original)

    def test_all_deleted_and_signed_zero(self):
        x, y, _ = example()
        rows = np.arange(len(y), dtype=np.int64)
        zeros = np.zeros(x.shape[1], np.float32)
        zeros[0] = -0.0
        self.assertEqual(
            verify(x, y, rows, None, zeros),
            {
                "maxError": 0.0,
                "residual": 0.0,
                "different": 1,
            },
        )
        zeros[-1] = np.finfo(np.float32).smallest_subnormal
        with self.assertRaises(ValueError):
            verify(x, y, rows, None, zeros)

    def test_midpoint_tie_vs_full_ulp_change(self):
        # In one dimension w=x/(1+x*x). Pick x to put the ideal fit at
        # the midpoint between 0.25 and the next FP32 value above it.
        lo = np.float32(0.25)
        hi = np.nextafter(lo, np.float32(1))
        mid = (float(lo) + float(hi)) / 2
        x = np.array([[2 * mid / (1 + np.sqrt(1 - 4 * mid * mid))]])
        args = x, np.ones(1), np.array([], np.int64), None
        counts = [verify(*args, np.array([value]))["different"] for value in (lo, hi)]
        self.assertEqual(sum(counts), 1)
        with self.assertRaises(ValueError):
            verify(*args, np.array([np.nextafter(hi, np.float32(1))]))

    def test_regularized_constant_and_corrupted_edit(self):
        x = np.ones((4, 1), np.float64)
        y = np.array([1.0, 1.0, 1.0, -1.0])
        ids = np.array([3], np.int64)
        candidate = np.array([0.75], np.float32)
        self.assertEqual(verify(x, y, ids, None, candidate)["different"], 0)
        with self.assertRaises(ValueError):
            verify(x, y, ids, np.ones(1), candidate)
        with self.assertRaises(ValueError):
            verify(x, y, ids, None, np.nextafter(candidate, np.float32(1)))

    def test_invalid_inputs(self):
        x, y, rows = example()
        weight = reference(x, y).astype(np.float32)
        args = [x, y, rows, y[rows], weight]
        for i, arr in enumerate(args):
            for bad in (arr.tolist(), arr.reshape(-1, 1), arr.astype(np.int32)):
                data = args.copy()
                data[i] = bad
                with self.subTest(i=i), self.assertRaises(ValueError):
                    verify(*data)
        for ids in (rows[::-1], rows - 1, rows + len(y), np.array([0, 0], np.int64)):
            with self.assertRaises(ValueError):
                verify(x, y, ids, None, weight)
        for i, bad in (
            (0, x[:, :0]),
            (0, x * np.nan),
            (1, y[:-1]),
            (1, y * 0),
            (1, y * np.inf),
            (3, y[:2]),
            (3, y[rows] * 2),
            (3, y[rows] * np.nan),
            (4, weight[:-1]),
            (4, weight * np.nan),
        ):
            data = args.copy()
            data[i] = bad
            with self.assertRaises(ValueError):
                verify(*data)
