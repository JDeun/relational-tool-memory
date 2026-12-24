"""Synthetic checks of signs, mask order and polynomial reconstruction."""

import unittest
from enum import IntEnum

from rtm_repair_memodaydory_cubecheck import verify


class CubeCheck(unittest.TestCase):
    def test_single_factor_and_pair_order(self):
        for mask in (1, 2, 3, 4, 5, 6, 7):
            v = tuple(int(i & mask == mask) for i in range(8))
            result = verify(v)
            with self.subTest(mask=mask):
                self.assertEqual(result[:8], tuple(int(i == mask) for i in range(8)))
                self.assertEqual(result[8:10], (int(mask == 7),) * 2)
                self.assertEqual(result[10:], (int(mask != 1), mask & 1))

    def test_unique_full_hit_and_unique_full_error(self):
        self.assertEqual(verify([0] * 7 + [1]), (0,) * 7 + (1, 1, 1, 1, 1))
        self.assertEqual(verify([1] * 7 + [0]), (1,) + (0,) * 6 + (-1,) * 5)

    def test_parity_is_locally_strict_without_global_uniqueness(self):
        odd = (0, 1, 1, 0, 1, 0, 0, 1)
        self.assertEqual(verify(odd), (0, 1, 1, -2, 1, -2, -2, 4, 1, 0, 0, 1))
        self.assertEqual(
            verify(1 - x for x in odd),
            (1, -1, -1, 2, -1, 2, 2, -4, -1, 0, 0, -1),
        )

    def test_any_matching_neighbor_prevents_strict_extremum(self):
        for neighbor in (3, 5, 6):
            for full in (0, 1):
                v = [1 - full] * 8
                v[neighbor] = v[7] = full
                with self.subTest(neighbor=neighbor, full=full):
                    self.assertEqual(verify(v)[8:10], (0, 0))

    def test_inverse_by_evaluating_the_multilinear_polynomial(self):
        for values in (
            [0] * 8,
            [1] * 8,
            [1, 0, 1, 1, 0, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 1, 1],
        ):
            result = verify(values)
            self.assertIs(type(result), tuple)
            self.assertEqual(len(result), 12)
            self.assertTrue(all(type(n) is int for n in result))
            a, b, c, d, e, f, g, h = result[:8]
            for i, value in enumerate(values):
                x, y, z = i & 1, (i >> 1) & 1, (i >> 2) & 1
                base = a + b * x + c * y + d * x * y
                extra = e + f * x + g * y + h * x * y
                self.assertEqual(base + z * extra, value)

    def test_validation_and_integer_conversion(self):
        class Hit(IntEnum):
            YES = 1

        self.assertEqual(verify([Hit.YES] * 8), (1,) + (0,) * 11)
        for values in ([0] * 7, [0] * 9, [0] * 7 + [-1], [2] + [0] * 7):
            with self.assertRaises(ValueError):
                verify(values)
        for bad in (0.0, "1", None, True):
            with self.assertRaises(TypeError):
                verify([0] * 7 + [bad])
