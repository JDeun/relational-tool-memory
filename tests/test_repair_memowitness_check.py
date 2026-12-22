"""Synthetic checks of common arithmetic expressions and noisy vote counts."""

import unittest

import numpy as np
import rtm_repair_memowitness_check as check
from rtm_repair_memocalc_feature import matches
from rtm_repair_memofixedmix_integrate import integrate


def aliased():
    rows = np.array(
        [
            ["(1, 2, 3)", "1", "10001"],
            ["(4, 5, 6)", "4", "4"],
            ["unavailable", "?", "?"],
        ]
    )
    witness = np.zeros((64, 2, 2, 2, 2), dtype=np.int8)
    # Only the first physical input distinguishes the two implementations.
    witness[:, 0, 0, :, 0] = -1
    witness[:, 0, 1, :, 0] = 1
    witness[:, 1, :, 0, 1] = -1
    witness[:, 1, :, 1, 1] = 1
    return np.repeat(rows[None], 64, axis=0), witness


class WitnessChecks(unittest.TestCase):
    def test_ranks(self):
        for u, v, expected in (
            (11, 31, 0),  # first coordinate
            (28, 68, 1),  # sum of the first two coordinates
            (210, 1188, 2),  # product of the first two, plus the last
            (100001, 100003, 3),
        ):
            records = np.array([["(11, 17, 23)", u, u], ["(31, 37, 41)", v, v]])
            np.testing.assert_array_equal(check._ranks(records), expected)

    def test_shared_expression_not_just_shared_family(self):
        # Include zero divisors and duplicate operands. Compare the joint
        # enumeration against matching each observation in isolation.
        for x, y in (((0, 8, 8), (3, 0, 6)), ((7, 3, 4, 1), (1, 2, 8, 9))):
            for first, second in (
                ((x[0], x[1]), (y[1], y[0])),
                ((-8, 4), (3, 0)),
                ((x[1] * x[2], 2), (y[1] * y[2], 6)),
            ):
                records = np.array([[repr(x), *first], [repr(y), *second]])
                expected = np.full((2, 2), 3)
                for h, b in np.ndindex(2, 2):
                    a, c = matches(x, first[h]), matches(y, second[b])
                    expected[h, b] = next((r for r in range(3) if a[r] & c[r]), 3)
                np.testing.assert_array_equal(check._ranks(records), expected)

    def test_alias_reversal_and_query_blindness(self):
        runs, w = aliased()
        np.testing.assert_array_equal(check.verify(runs, w), w)
        runs[:, 2] = "1111"
        check.verify(runs, w)
        for index in ((0, 0, 1, 0, 1), (1, 1, 1, 0, 1)):
            bad = w.copy()
            bad[index] = 1
            with self.assertRaises(AssertionError):
                check.verify(runs, bad)
        # Negating every decision preserves symmetry but reverses its meaning.
        with self.assertRaises(AssertionError):
            check.verify(runs, -w)
        for bad in (w.astype(float), w.astype(np.uint8), 2 * w, w[:-1]):
            with self.assertRaises(ValueError):
                check.verify(runs, bad)
        with self.assertRaises(ValueError):
            check.verify(runs[:, :2], w)

    def test_single_order_and_tie(self):
        base = np.zeros((2, 3, 64, 2, 2, 2, 3), dtype=np.int8)
        base[1, :, 5, 0, :, :, 0] = [[1, 1], [-1, -1]]
        base[..., 2] = -base[..., 0]
        flip = np.broadcast_to(base[..., None, None, :], (*base.shape[:-1], 2, 3, 3))
        y = check.score(base, flip)
        # One of eight rows in field one reads the old version. Its
        # unconditional error rate is 21%, the other seven rows tie.
        expected = np.full((2, 16, 4, 3), 0.5)
        changed = np.zeros_like(expected)
        expected[1, 1] += np.array([0.29, 0, -0.29]) / 8
        changed[1, 1, :, 1:] = 1 / 8
        np.testing.assert_allclose(y["groups"], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(y["changed"], changed, atol=1e-12, rtol=0)

    def test_arbitrary_method_count(self):
        rng = np.random.default_rng(7998)
        for k in (1, 21):
            shape = (2, 3, 64, 2, 2, 2)
            base = rng.integers(-1, 2, (*shape, k), dtype=np.int8)
            flip = rng.integers(-1, 2, (*shape, 2, 3, k), dtype=np.int8)
            y = check.score(base, flip)
            z = integrate(base, flip)
            z["summary"] = z["groups"].mean((1, 2))
            for name, expected in z.items():
                np.testing.assert_allclose(y[name], expected, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            check.score(base, flip[..., :-1])
        base.flat[0] = 2
        with self.assertRaises(ValueError):
            check.score(base, flip)
