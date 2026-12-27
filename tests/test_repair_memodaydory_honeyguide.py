import unittest

import rtm_repair_memodaydory_honeyguide as m
import torch


class Voting(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual([m.cutoff(i) for i in (0, 4, 5, 8, 10)], [1, 5, 5, 7, 9])

    def test_stop(self):
        self.assertEqual(m.decide([True] * 8, 7), (True, 7))
        self.assertEqual(m.decide([False] * 8, 7), (False, 2))
        self.assertEqual(m.decide([], 1), (False, 0))

    def test_three(self):
        table = torch.tensor([[False, True, True]] * 5)
        out = m.policies(table)
        self.assertEqual(out["single"]["active"], 0)
        self.assertEqual(out["single"]["visits"], 1)
        self.assertEqual(out["triple"]["active"], 1)
        self.assertEqual(out["triple"]["visits"], 15)
        self.assertEqual(m.policies(~table)["triple"]["visits"], 3)
