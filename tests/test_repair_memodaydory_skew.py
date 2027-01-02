"""Hand-computed bounds for synthetic paired timings and exact drift limits."""

import unittest

from rtm_repair_memodaydory_skew import bounds, signs


def envelope(c, shared, separate):
    return {
        "shared": [(c, -shared), (c, shared)],
        "separate": [(c, -separate), (c, separate)],
    }


class Skew(unittest.TestCase):
    def test_starting_tie_and_no_drift(self):
        self.assertEqual(bounds((10,), (10,), (0,), (2,), 3, 2, 2), envelope(0, 80, 80))
        self.assertEqual(signs(0, 80, 0, 1), [0, 0])
        self.assertEqual(signs(0, 80, 1, 100), [-1, 1])
        self.assertEqual(signs(3, 80, 0, 100), [1, 1])
        self.assertEqual(signs(-3, 80, 0, 100), [-1, -1])

    def test_exact_one_and_five_percent_boundaries(self):
        # At opposite endpoints the slope magnitude is the sum of the times.
        for percent in (1, 5):
            a, b = 100 + percent, 100 - percent
            c = 2 * percent
            self.assertEqual(
                bounds((a,), (b,), (1,), (0,), 2, 1, 1), envelope(c, 200, 200)
            )
            self.assertEqual(signs(c, 200, percent, 100), [0, 1])
            self.assertEqual(signs(-c, 200, percent, 100), [-1, 0])
            self.assertEqual(signs(c, 200, percent * 100 - 1, 10000), [1, 1])
            self.assertEqual(signs(-c, 200, percent * 100 - 1, 10000), [-1, -1])
            self.assertEqual(signs(c, 200, percent * 100 + 1, 10000), [-1, 1])
            self.assertEqual(signs(-c, 200, percent * 100 + 1, 10000), [-1, 1])

    def test_complete_shared_cancellation(self):
        # Reversing the positions cancels a shared trend. Independent trends
        # can still add both magnitudes, including when nominal times tie.
        self.assertEqual(
            bounds((10, 10), (10, 10), (0, 4), (4, 0), 5, 2, 2), envelope(0, 0, 320)
        )
        self.assertEqual(
            bounds((11, 11), (10, 10), (0, 4), (4, 0), 5, 2, 2), envelope(16, 0, 336)
        )
        self.assertEqual(signs(0, 0, 99, 100), [0, 0])
        self.assertEqual(signs(16, 0, 5, 100), [1, 1])
        self.assertEqual(signs(16, 336, 5, 100), [-1, 1])
        # Distinct positions can also have exactly equal weighted slopes.
        self.assertEqual(bounds((4,), (3,), (3,), (4,), 5, 3, 2), envelope(24, 0, 0))

    def test_partial_cancellation_with_unequal_weights(self):
        a, b = (3, 5, 2), (5, 1, 3)
        u, v = (0, 3, 2), (3, 0, 1)
        # Per-pair signed slopes are -63, +39 and +13.
        self.assertEqual(bounds(a, b, u, v, 4, 2, 3), envelope(-21, 11, 115))
        self.assertEqual(bounds(b, a, v, u, 4, 3, 2), envelope(21, 11, 115))
        self.assertEqual(bounds(a, b, v, u, 4, 2, 3), envelope(-21, 11, 115))

    def test_large_integer_cancellation_and_eight_pairs(self):
        n = 2**131 + 9
        self.assertEqual(
            bounds((n + 1,) * 8, (n,) * 8, (0, 1) * 4, (1, 0) * 4, 2, 1, 1),
            envelope(8, 0, 8 * (2 * n + 1)),
        )
        # A one-unit change in a product far beyond float precision matters.
        self.assertEqual(signs(n, n * n, 1, n), [0, 1])
        self.assertEqual(signs(n, n * n - 1, 1, n), [1, 1])
        self.assertEqual(signs(n, n * n + 1, 1, n), [-1, 1])
        self.assertEqual(signs(-n, n * n + 1, 1, n), [-1, 1])

    def test_invalid_fraction_or_integer(self):
        for args in (
            (1, -1, 0, 1),
            (0, 1, -1, 2),
            (0, 1, 0, 0),
            (0, 1, 0, -1),
            (1, 0, 1, 1),
            (1, 2, 11, 10),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                signs(*args)
        for i in range(4):
            for bad in (True, 1.0, None):
                args = [1, 2, 1, 5]
                args[i] = bad
                with self.subTest(i=i, bad=bad), self.assertRaises(ValueError):
                    signs(*args)

    def test_invalid_rows_and_positions(self):
        valid = [(5,), (3,), (0,), (1,), 3, 2, 1]
        for i, bad in (
            (0, [5]),
            (1, ()),
            (2, (0, 2)),
            (0, (0,)),
            (1, (-1,)),
            (2, (-1,)),
            (3, (3,)),
            (2, (1,)),
            (4, 1),
            (5, 0),
            (6, -1),
            (0, (True,)),
            (3, (1.0,)),
            (6, True),
        ):
            args = valid.copy()
            args[i] = bad
            with self.subTest(i=i, bad=bad), self.assertRaises((ValueError, TypeError)):
                bounds(*args)
        for count in (0, 9):
            with self.assertRaises(ValueError):
                bounds((1,) * count, (1,) * count, (0,) * count, (1,) * count, 2, 1, 1)
