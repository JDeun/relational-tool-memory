"""Toy integer reference for exact FP32 subset outcomes and permutation credit."""

import itertools
import unittest

import numpy as np
from rtm_repair_memodaydory_parity_check import check


def _units(x):
    # All finite binary32 values are exact multiples of 2**-149.
    num, den = float(x).as_integer_ratio()
    return num * ((1 << 149) // den)


def brute(base, plus, minus, yes):
    votes = np.empty((16, *yes.shape), dtype=bool)
    credits = np.zeros((4, *yes.shape), dtype=np.int64)
    for row in range(len(yes)):
        b, p, m = ([_units(v) for v in x[row]] for x in (base, plus, minus))
        for j in (0, 1):
            k = 1 - j
            # Scale by another four to keep every increment integral.
            r = p[j] - m[j]
            s = p[k] - m[k]
            t = p[j] + m[j] - 2 * b[j]
            u = p[k] + m[k] - 2 * b[k]
            changes = (r + s, r - s, t + u, t - u)
            for ordering in itertools.permutations(range(4)):
                current = 4 * b[j]
                mask = 0
                votes[mask, row, j] = current > 0
                for component in ordering:
                    before = int((current > 0) == yes[row, j])
                    current += changes[component]
                    mask |= 1 << component
                    votes[mask, row, j] = current > 0
                    after = int((current > 0) == yes[row, j])
                    credits[component, row, j] += after - before
    return votes, credits


class ExactParity(unittest.TestCase):
    def test_all_orderings_and_extreme_cancellation(self):
        info = np.finfo(np.float32)
        big, tiny = info.max, info.smallest_subnormal
        values = np.array(
            [
                [0, -0.0, tiny, 0, 0, 0],
                [big, -big, tiny, -tiny, -big, big],
                [-big, big, 0, tiny, big, big],
                [-tiny, tiny, 0, -0.0, tiny, -tiny],
                [1, 2, -3, 2, 0, 1],
                [0, -3, 1, 4, 3, -1],
            ],
            dtype=np.float32,
        )
        yes = np.array([[True, False], [False, True]] * 3)
        args = *np.hsplit(values, 3), yes
        snapshot = values.copy(), yes.copy()
        votes, credits = check(*args)
        expected, summed = brute(*args)
        self.assertEqual(votes.dtype, np.bool_)
        self.assertEqual(credits.dtype, np.int64)
        np.testing.assert_array_equal(votes, expected)
        np.testing.assert_array_equal(credits, summed)
        np.testing.assert_array_equal(votes[0], args[0] > 0)
        np.testing.assert_array_equal(votes[15], args[1] > 0)
        # The common odd change here is a quarter of the least subnormal.
        self.assertTrue(votes[1, 0].all())
        np.testing.assert_array_equal(values, snapshot[0])
        np.testing.assert_array_equal(yes, snapshot[1])

    def test_individual_bits_and_signed_credit(self):
        base = np.zeros((1, 2), dtype=np.float32)
        yes = np.ones_like(base, dtype=bool)
        for i in range(4):
            plus = np.array([[1, -1 if i % 2 else 1]], dtype=np.float32)
            minus = -plus if i < 2 else plus
            votes, credits = check(base, plus, minus, yes)
            active = (np.arange(16) & (1 << i)) != 0
            np.testing.assert_array_equal(votes[:, 0, 0], active)
            np.testing.assert_array_equal(votes[:, 0, 1], active & (i % 2 == 0))
            single = np.zeros_like(credits)
            single[i] = 24 * (plus > 0)
            np.testing.assert_array_equal(credits, single)
            flipped, losses = check(base, plus, minus, ~yes)
            np.testing.assert_array_equal(flipped, votes)
            np.testing.assert_array_equal(losses, -credits)

    def test_randomized_pairs_and_endpoint_exchange(self):
        rng = np.random.default_rng(123)
        b, p, m = rng.normal(size=(3, 19, 2)).astype(np.float32)
        yes = rng.random((19, 2)) > 0.5
        votes, credits = check(b, p, m, yes)
        expected, summed = brute(b, p, m, yes)
        np.testing.assert_array_equal(votes, expected)
        np.testing.assert_array_equal(credits, summed)
        swap, other = check(*(a[:, ::-1] for a in (b, p, m, yes)))
        np.testing.assert_array_equal(swap, votes[..., ::-1])
        np.testing.assert_array_equal(other, credits[..., ::-1])
        unchanged, none = check(b, b, b, yes)
        self.assertFalse(none.any())
        self.assertTrue((unchanged == (b > 0)).all())

    def test_invalid_inputs(self):
        x = np.ones((3, 2), dtype=np.float32)
        yes = x > 0
        for index in range(3):
            for invalid in (
                x.tolist(),
                x.astype(np.float64),
                x.astype(np.int32),
                x[:1],
                x[:, :1],
                x[None],
                np.ma.masked_array(x),
                x * np.nan,
                x * np.inf,
                x * -np.inf,
            ):
                args = [x, x, x, yes]
                args[index] = invalid
                with self.assertRaises(ValueError):
                    check(*args)
        for invalid in (None, yes.tolist(), x, yes[0], yes.T, yes[:0]):
            with self.assertRaises(ValueError):
                check(x, x, x, invalid)
