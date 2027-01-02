import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_angler as a


class RandomizedLogs(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(a.choose(Q(1, 3), Q(1, 3)), 1)
        self.assertEqual(a.choose(Q(1, 3), Q(1, 2)), -1)

    def test_conditional_means(self):
        r = [(-1, 1, -1, 1, Q(1, 4)), (1, 1, 1, -1, Q(1, 2)), (1, 1, 1, 1, Q(1, 4))]
        first, second = a.regress(r)
        self.assertEqual(first, Q(-1, 2))
        self.assertEqual(second, {(-1, 1): -1, (1, 1): Q(-1, 3)})
        self.assertNotIn((1, -1), second)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            a.regress([])

    def test_masks(self):
        w = a.Wire(-1, 1, -1, 1)
        x = (1, -1, 1)
        policy = {(-1, -1): 1, (-1, 1): -1}
        rows = list(a.log(w, x, (-1, policy)))
        self.assertEqual(sum(row[-1] for row in rows), 1)
        self.assertEqual({r[:3] for r in rows}, {(-1, -1, 1), (-1, 1, -1)})

    def test_imitation(self):
        w = a.Wire(-1, 1, -1, 1)
        x = (-1, -1, -1)
        p = {(1, -1): -1, (1, 1): 1}
        self.assertEqual(a.evaluate(w, x, 1, p, Q(2, 3)), Q(19, 32) + Q(11, 96))
