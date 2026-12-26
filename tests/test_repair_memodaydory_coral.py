import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_coral as c


class TestCoral(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(c.solve([1, 2, 0], []), (0, (Q(1, 5), Q(2, 5), 0)))

    def test_plane(self):
        self.assertEqual(
            c.solve([1, 2, 3], [[1, 0, 0], [0, 1, 0]]), (2, (0, 0, Q(1, 3)))
        )

    def test_redundant(self):
        self.assertEqual(
            c.solve([2, 0, 0], [[0, 1, 1], [0, 2, 2], [0, 0, 0]]), (1, (Q(1, 2), 0, 0))
        )

    def test_infeasible(self):
        self.assertEqual(c.solve([2, 3, 0], [[1, 0, 0], [0, 1, 0]]), (2, None))

    def test_small_component(self):
        self.assertEqual(c.solve([1, 2.0**-55, 0], [[1, 0, 0]]), (1, (0, 2**55, 0)))

    def test_nonorthogonal(self):
        self.assertEqual(c.solve([1, 1, 1], [[1, 1, 0], [1, 0, 1]]), (2, (-1, 1, 1)))
