import unittest

import rtm_repair_memodaydory_brookmartin as b


class Frontier(unittest.TestCase):
    def test_ambiguous(self):
        p = (b.Q(2, 5), b.Q(3, 10), b.Q(3, 10))
        self.assertEqual(b.rule(p, 0), (1, 0, 0))
        self.assertEqual(b.rule(p, 1), (0, 0, 0))
        self.assertEqual(b.score(p, (0, 0, 0)), (b.Q(2, 3), b.Q(1, 3)))
