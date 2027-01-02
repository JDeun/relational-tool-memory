import unittest

import rtm_repair_memodaydory_pearlfish as f


class Pearlfish(unittest.TestCase):
    def test_ambiguity_without_disjoint_pairs(self):
        self.assertEqual(f.intersection((3, 5, 6)), 0)
        self.assertEqual(f.intersection((3, 5)), 1)

    def test_tied_actions(self):
        self.assertEqual(f.optimal_mask((4, 3, 4, 4, 1)), 13)

    def test_abstain(self):
        self.assertEqual(f.terminal(11, 10), 63)
        self.assertEqual(f.terminal(1, 12), 48)

    def test_cancellation(self):
        d, scale = f.compress((0,) * 8 + (1,) * 3 + (9,) * 2)
        self.assertEqual(d, (5, 0, 0, 0, -2, 0))
        self.assertEqual(scale, 343)

    def test_irrelevant_probe(self):
        current = (11, 10)
        rows = ((44, 40, 44, 40),) * 6
        reward = f.values(current, rows)
        self.assertEqual(reward[0] - reward[-1], 21)
