"""Synthetic execution positions and exact timing envelopes."""

import unittest

import numpy as np
from rtm_repair_memodaydory_skewcheck import vertices


class SkewCheck(unittest.TestCase):
    def test_single_pair_and_multipliers(self):
        result = vertices((7,), (2,), (0,), (3,), 4, 2, 3)
        expected = [(24, -60), (24, 60)]
        self.assertEqual(result, {"shared": expected, "separate": expected})

    def test_cancellation_and_row_swap(self):
        out = vertices((2, 2), (1, 1), (0, 2), (2, 0), 3, 1, 1)
        self.assertEqual(out["shared"], [(4, 0), (4, 0)])
        self.assertEqual(out["separate"], [(4, -12), (4, 12)])
        opposite = vertices((1, 1), (2, 2), (2, 0), (0, 2), 3, 1, 1)
        self.assertEqual(opposite["separate"], [(-4, -12), (-4, 12)])

    def test_eight_pairs_and_exact_large_integers(self):
        x = 2**62
        out = vertices(
            (np.int64(x),) * 8, (x,) * 8, (0, 1) * 4, (1, 0) * 4, 2, np.int64(5), 3
        )
        self.assertEqual(out["shared"], [(16 * x, 0)] * 2)
        self.assertEqual(out["separate"], [(16 * x, -64 * x), (16 * x, 64 * x)])
        for pair in out["separate"]:
            self.assertTrue(all(type(n) is int for n in pair))

    def test_invalid_inputs(self):
        for index, bad in (
            (0, []),
            (0, (1, 2)),
            (0, (False,)),
            (1, (0,)),
            (2, (1,)),
            (2, (-1,)),
            (3, (2,)),
            (3, (1.0,)),
            (4, 1),
            (5, 0),
            (6, -1),
        ):
            args = [(1,), (2,), (0,), (1,), 2, 1, 1]
            args[index] = bad
            with self.subTest(index=index), self.assertRaises((TypeError, ValueError)):
                vertices(*args)
        for n in (0, 9):
            with self.assertRaises(ValueError):
                vertices((1,) * n, (1,) * n, (0,) * n, (1,) * n, 2, 1, 1)
