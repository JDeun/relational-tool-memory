import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_pudu as p


class Minimax(unittest.TestCase):
    def test_linear(self):
        self.assertEqual(p.solve([[0, 1], [2, 1]], [1, 4]), (Q(3, 2), 1))
        self.assertIsNone(p.solve([[1, 2], [2, 4]], [1, 2]))

    def test_game(self):
        pool = dict(zip(p.EYE, range(4)))
        value, prior = p.dual(pool)
        self.assertEqual(value, Q(1, 4))
        mix, scores = p.primal(pool, prior, value)
        self.assertEqual(scores, [Q(1, 4)] * 4)
        self.assertEqual(sorted(mix), [(Q(1, 4), i) for i in range(4)])

    def test_replay(self):
        self.assertEqual(p.mass((1, -1), 3), 0)
        self.assertEqual(p.mass((1, -1), 1), Q(2, 3) * p.mass((1, -1), 0))
        self.assertEqual(p.mass((), -1), 1)

    def test_tie(self):
        self.assertEqual(p.oracle(p.EYE[0], 0, 0), ((p.FALL,) * 4, 0))
