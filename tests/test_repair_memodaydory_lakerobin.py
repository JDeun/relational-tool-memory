import unittest

import rtm_repair_memodaydory_lakerobin as l


class Distances(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(l.tv({1: 1, 2: 0}, {1: 0, 2: 1}), 1)

    def test_moment(self):
        self.assertEqual(l.s.characters(l.s.BASE, "none")[0, 4], l.s.Q(1, 4))
