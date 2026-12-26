import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_fossa as f


class Trees(unittest.TestCase):
    def test_single(self):
        labels = tuple(e[3] for e in f.EVENTS)
        self.assertEqual(f.solve(labels), 1)
        self.assertEqual(f.solve(labels, (0, 1, 2, 3)), 4)

    def test_multiplexer(self):
        labels = tuple(e[1] if e[0] < 0 else e[2] for e in f.EVENTS)
        self.assertEqual(f.solve(labels), 2)
        self.assertEqual(min(f.solve(labels, o) for o in f.ORDERS), Q(5, 2))

    def test_constant_and_full(self):
        self.assertEqual(f.solve((1,) * 16), 0)
        self.assertEqual(f.solve(f.EVENTS), 4)

    def test_radius(self):
        self.assertEqual(
            [len(f.requests((1,) * 4, i)) for i in range(5)], [1, 5, 11, 15, 16]
        )
