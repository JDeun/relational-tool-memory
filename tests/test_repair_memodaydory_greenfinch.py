"""Hand fixtures for signal directions and non-anticipating projection choices."""

import unittest
from itertools import product

import rtm_repair_memodaydory_greenfinch as g


class TestGreenfinch(unittest.TestCase):
    def test_state(self):
        prior, answer, means = g.case(1, -1, 1, -1)
        self.assertEqual((prior, answer), (1, -1))
        self.assertEqual(means, (1, -1, 1, 1, 1, -1, 0, 0, 1, -1))
        self.assertEqual(g.channel((1,) * 10, means), 25**5 * 7**3 * 16**2)
        self.assertEqual(
            g.case(1, -1, -1, 1), (2, 1, (1, -1, -1, -1, -1, 1, -1, 1, 0, 0))
        )
        self.assertEqual(g.case(1, 1, 1, 0)[2][-4:], (0, 0, 0, 0))

    def test_tie(self):
        self.assertEqual(g.decision((3, 3)), (1, 3))

    def test_tiny_selector(self):
        # A first bit selects which of two remaining bits is the answer.
        table = {}
        for a, b, c in product((-1, 1), repeat=3):
            answer = b if a == 1 else c
            table[a, b, c] = (1, 0) if answer == -1 else (0, 1)
        fixed, adaptive = g.frontier(table)
        self.assertEqual(fixed[()], 4)
        self.assertEqual(max(v for s, v in fixed.items() if len(s) <= 2), 6)
        self.assertEqual(adaptive, [4, 6, 8, 8])
