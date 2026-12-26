"""Toy full-refit checks with synthetic alternate labels and scenario deletions."""

import unittest

import numpy as np
import rtm_repair_memodaydory_slope_fit as slope_fit
from rtm_repair_memodaydory_slope_refit import Refit


def rows():
    rng = np.random.default_rng(115)
    n, width = 64, 13
    order = rng.permutation(n)
    h = rng.normal(size=(n, width)).astype(np.float32)
    grad = rng.normal(size=(n, width)).astype(np.float32)
    margin = rng.normal(size=n).astype(np.float32)
    a = rng.normal(size=n)
    a[::3] = 0
    return h, grad, margin, a, order // 8, order % 4


def reference(inputs, codes):
    h, gradient, margin, a, scenario, bit = inputs
    indices = [j for j, group in enumerate(scenario) if codes[group] != 16]
    target = np.array(
        [bool(int(codes[scenario[j]]) & (1 << int(bit[j]))) for j in indices]
    )
    return slope_fit.fit(
        h[indices], gradient[indices], margin[indices], target, a[indices]
    )


class TestRefit(unittest.TestCase):
    def assert_same(self, actual, expected):
        self.assertEqual(set(actual), {"vector", "direct", "mean"})
        for name, x in actual.items():
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape, expected[name].shape)
            self.assertEqual(x.tobytes(), expected[name].tobytes(), name)

    def test_repeated_mixed_codes_match_full_fit(self):
        inputs = rows()
        rng = np.random.default_rng(9)
        candidates = [Refit(*inputs, trim=trim) for trim in (False, True)]
        initial = np.arange(8, dtype=np.uint8)
        corrections = [rng.integers(0, 17, 8, dtype=np.uint8) for _ in range(21)]
        for group in range(8):
            deletion = initial.copy()
            deletion[group] = 16
            corrections.append(deletion)
        for codes in (initial, *corrections, np.full(8, 15, np.uint8), initial):
            before = codes.copy()
            expected = reference(inputs, codes)
            for obj in candidates:
                result = obj.apply(codes)
                self.assert_same(result, expected)
                for x in result.values():
                    x[...] = 0
                self.assert_same(obj.apply(codes), expected)
            np.testing.assert_array_equal(codes, before)

    def test_no_aliases_and_payload_only(self):
        codes = np.array([1, 2, 4, 8, 16, 14, 3, 0], np.uint8)
        for trim in (False, True):
            inputs = tuple(x[::-1] for x in rows())
            expected = reference(inputs, codes)
            n = np.count_nonzero(inputs[3]) if trim else len(inputs[0])
            obj = Refit(*inputs, trim=trim)
            self.assertEqual(obj.nbytes, n * (2 * 13 * 4 + 4 + 8 + 2 * 8))
            for retained, original in zip(obj._arrays, inputs, strict=True):
                self.assertTrue(retained.flags.owndata)
                self.assertFalse(retained.flags.writeable)
                self.assertFalse(np.shares_memory(retained, original))
                original[...] = 0
            self.assert_same(obj.apply(codes), expected)

    def test_all_inactive_deleted_or_degenerate(self):
        for trim in (False, True):
            args = rows()
            codes = np.zeros(8, dtype=np.uint8)
            with self.assertRaises(ValueError):
                Refit(*args, trim=trim).apply(np.full(8, 16, np.uint8))
            args[3][args[4] != 5] = 0
            obj = Refit(*args, trim=trim)
            partial = codes.copy()
            partial[5] = 16
            with self.assertRaises(ValueError):
                obj.apply(partial)
            self.assert_same(obj.apply(codes), reference(args, codes))
            args[1][:] = 0
            with self.assertRaises(ValueError):
                Refit(*args, trim=trim).apply(codes)
            args[3][:] = 0
            empty = Refit(*args, trim=trim)
            if trim:
                self.assertEqual(empty.nbytes, 0)
            with self.assertRaises(ValueError):
                empty.apply(codes)

    def test_bad_inputs_and_codes(self):
        args = rows()
        with self.assertRaises(ValueError):
            Refit(*args, trim=1)
        for j, x in enumerate(args):
            for bad in (None, x[:-1], x.astype(np.int16)):
                with self.assertRaises(ValueError):
                    Refit(*args[:j], bad, *args[j + 1 :])
            for value in (np.nan, np.inf) if j < 4 else (-1, 8 if j == 4 else 4):
                bad = x.copy()
                bad[0] = value
                with self.assertRaises(ValueError):
                    Refit(*args[:j], bad, *args[j + 1 :], trim=True)
        obj = Refit(*args)
        for codes in (
            None,
            [0] * 8,
            np.zeros(8, dtype=np.int8),
            np.zeros((8, 1), np.uint8),
            np.zeros(7, np.uint8),
            np.full(8, 17, np.uint8),
        ):
            with self.assertRaises(ValueError):
                obj.apply(codes)
