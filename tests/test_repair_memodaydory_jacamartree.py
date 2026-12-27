import unittest

import rtm_repair_memodaydory_jacamartree as j


class Replies(unittest.TestCase):
    def test_first(self):
        self.assertEqual(j.solve(0)[0], j.Q(1, 4))
        self.assertEqual(j.solve(1)[0], j.fixed((0,)))
        self.assertEqual(sum(j.PR[0]), 48)

    def test_reverse(self):
        s = (1, 0, 0, 0)
        self.assertEqual(j.factor(s, 0, 0), 7)
        self.assertEqual(j.stop(s, 3)[1], (1, None, None, None))
