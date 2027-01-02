import unittest

import numpy as np
from rtm_revive_ceiling import DEN, WEIGHT, mass


class Bounds(unittest.TestCase):
    h = [[0] * 4] * 3 + [[3, 12, 15, 7]]

    def values(self, q, edit=-1):
        return mass(self.h, q, edit).max(2).sum(1)

    def test_shared(self):
        np.testing.assert_array_equal(
            self.values([0, 0, 0, 0, 100, 0, 0, 0]),
            np.array([4, 4, 16, 8]) * (DEN // 16),
        )

    def test_independent(self):
        for j in (-1, 0, 1, 2, 3):
            np.testing.assert_array_equal(
                self.values([0] * 7 + [100], j), np.array([16, 16, 1, 1]) * (DEN // 256)
            )

    def test_edit(self):
        for j in [0, 1]:
            u = self.values([100] + [0] * 7, j)
            self.assertEqual(u[j], DEN)
            self.assertEqual(u[1 - j], DEN // 15)
            self.assertEqual(u[2], DEN // 15)

    def test_bound(self):
        for w in WEIGHT:
            for j in range(-1, 4):
                self.assertLessEqual(max(self.values(w, j)), 13 * DEN // 16)
