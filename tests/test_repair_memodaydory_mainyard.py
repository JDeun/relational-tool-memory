"""Constructed plan sets, independent of the registered evaluation grid."""

import unittest

import rtm_repair_memodaydory_mainyard as m


class MainyardTest(unittest.TestCase):
    def test_tied_complete_plans(self):
        self.assertEqual(m.options([8, 0, 0], [0, 8, 8]), (1, 1, 7, 6, 6))

    def test_priority_is_not_minimum(self):
        n, lower, words = m.solve([(3, 4), (2, 4)])
        self.assertEqual((n, len(lower), words), (2, 1, [(1, 2)]))

    def test_pairwise_overlap_is_not_sufficient(self):
        n, lower, words = m.solve([(3,), (5,), (6,)])
        self.assertEqual((n, len(lower), len(words)), (2, 1, 2))
        with self.assertRaises(ArithmeticError):
            m.verify([(3,), (5,), (6,)], [0], [(0,)])

    def test_disjoint_later(self):
        rows = [(1, 3, 1), (1, 3, 2), (1, 3, 4), (1, 3, 1)]
        n, lower, words = m.solve(rows)
        self.assertEqual((n, len(lower), len(words)), (3, 3, 3))
        self.assertEqual(m.encode(words), ["000", "001", "002"])
        with self.assertRaises(ArithmeticError):
            m.verify(rows, [0, 3], words)

    def test_shared_first_action_different_replies(self):
        self.assertTrue(m.incompatible((4,), (8,)))
        self.assertEqual(m.encode([(0, 9, 10, 12, 13)]), ["09acd"])
