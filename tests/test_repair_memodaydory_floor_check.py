"""Synthetic checks of all eight-bit resource edit plans."""

import unittest

import numpy as np
from rtm_repair_memodaydory_floor_check import enumerate_plans


def filled(value):
    return np.full((3, 10, 8), value, dtype=np.int64)


class FloorCheck(unittest.TestCase):
    def test_ties_and_multiple_maxima(self):
        wins = enumerate_plans(filled(5), filled(70), filled(50))
        self.assertEqual(wins.shape, (256, 3, 3))
        self.assertEqual(wins.dtype, np.bool_)
        self.assertFalse(wins[0].any())
        self.assertTrue(wins[1:, :, 0].all())
        self.assertFalse(wins[:-1, :, 1:].any())
        self.assertTrue(wins[-1].all())

    def test_distinct_binding_paths_and_per_repeat_bits(self):
        ns, peak, base = filled(100), filled(300), filled(100)
        # Non-direct paths would make every strict win impossible if included.
        ns[:, (1, 5, 6, 9)] = 1
        peak[:, (1, 5, 6, 9)] = base[:, (1, 5, 6, 9)] = 0
        ns[:, 0] = 2
        peak[:, 3], base[:, 3] = 120, 60
        peak[:, 4], base[:, 4] = 170, 130
        ns[:, 2], peak[:, 2], base[:, 2] = 1, 80, 60
        indices = np.array([[0, 2, 5], [3, 7, 4], [6, 0, 1]])
        for r, (t, p, e) in enumerate(indices):
            ns[r, 2, t] = 9  # 9 + 7 = 16, tied with direct 0
            peak[r, 2, p], base[r, 2, p] = 120, 110
            peak[r, 2, e] = 100  # 100 - 60 = 40, tied with direct 4
        saved = tuple(a.copy() for a in (ns, peak, base))
        expected = (np.arange(256)[:, None, None] & (1 << indices)) != 0
        np.testing.assert_array_equal(enumerate_plans(ns, peak, base), expected)
        for a, old in zip((ns, peak, base), saved, strict=True):
            np.testing.assert_array_equal(a, old)
        # Move the binding controls to 7 and 8, reverse the repeats and batches.
        order = [7, 1, 2, 8, 4, 5, 6, 0, 3, 9]
        swapped = enumerate_plans(*(a[::-1, order, ::-1] for a in saved))
        reverse_bits = [int(f"{mask:08b}"[::-1], 2) for mask in range(256)]
        np.testing.assert_array_equal(swapped, expected[reverse_bits, ::-1])

    def test_unattainable_strict_floors_and_zero_extra(self):
        ns, peak, base = filled(7), filled(100), filled(50)
        ns[0, 8] = 1
        base[1, 2, 7] = 100
        base[2, 7] = 100
        wins = enumerate_plans(ns, peak, base)
        self.assertFalse(wins[:, 0, 0].any())
        self.assertFalse(wins[:, 1, 1].any())
        self.assertFalse(wins[:, 2, 2].any())
        np.testing.assert_array_equal(wins[-1], ~np.eye(3, dtype=bool))

    def test_python_integer_totals(self):
        ns, peak, base = filled(10), filled(100), filled(25)
        limit = np.iinfo(np.int64).max
        ns[0, 2] = limit
        ns[1] = limit
        ns[1, 2] = 10
        ns[2] = limit
        wins = enumerate_plans(ns, peak, base)
        self.assertFalse(wins[:-1, 0, 0].any())
        self.assertTrue(wins[-1, 0, 0])
        self.assertTrue(wins[:, 1, 0].all())
        self.assertFalse(wins[0, 2, 0])
        self.assertTrue(wins[1:, 2, 0].all())

    def test_bad_inputs(self):
        x = filled(1)
        for i in range(3):
            for bad in (
                None,
                x.tolist(),
                x.astype(np.int32),
                x[:2],
                np.ma.masked_array(x),
            ):
                inputs = [x, x, x]
                inputs[i] = bad
                with self.assertRaises(ValueError):
                    enumerate_plans(*inputs)
        for i, value in ((0, 0), (0, -1), (1, 0), (2, 2), (2, -1)):
            inputs = [x.copy(), x.copy(), x.copy()]
            inputs[i][2, 9, 7] = value
            with self.assertRaises(ValueError):
                enumerate_plans(*inputs)
