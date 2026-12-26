import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_holmium as h


class TestHolmium(unittest.TestCase):
    def test_window_direction(self):
        self.assertEqual(h.influence([(2, 3, 5)]), [[2, 3, 5], [0, 2, 3], [0, 0, 2]])

    def test_exact_rank(self):
        self.assertEqual(
            h.rank([[0, F(1, 7), 1], [0, 1, 7], [0, 1, 7 + F(1, 10**24)]]), 2
        )

    def test_zero_taps(self):
        self.assertEqual(h.profile([(0, 3, 5)])["ranks"], [1, 2, 2])
        self.assertEqual(h.profile([(0, 0, 2)])["ranks"], [1, 1, 1])
        self.assertIsNone(h.collision((0, 0, 2)))

    def test_collision(self):
        for taps, gap in [((2, 1, 3), 4), ((0, F(-1, 2), 3), F(1, 4))]:
            a, b = h.collision(taps)["effects"]
            self.assertEqual(b[0], a[0])
            self.assertEqual(b[1] - a[1], gap)

    def test_shared_basis(self):
        write = h.basis(2, 0, [[1, 2], [1, 2]])
        data = h.profile([(3, 2, 4), (0, 1, 2)], write)
        self.assertEqual(data["coefficients"], 2)
        self.assertEqual(data["write_rank"], 1)
        self.assertEqual(data["ranks"], [2, 4, 5])
        self.assertEqual(data["effective_ranks"], [1, 1, 1])

    def test_hidden_direction(self):
        write = h.basis(1, 0, [[1]])
        self.assertEqual(h.profile([(0, 2, 3)], write)["effective_ranks"], [0, 0, 0])

    def test_shape_guard(self):
        with self.assertRaises(ValueError):
            h.influence([(1, 2)])


if __name__ == "__main__":
    unittest.main()
