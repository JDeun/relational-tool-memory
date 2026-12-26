import unittest

import rtm_repair_memodaydory_chlorine as c
import torch


class Chlorine(unittest.TestCase):
    def test_count(self):
        self.assertEqual(len(c.GRID), 96)

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            c.columns(list(range(6)), [[1, 2], [0, 3], [4, 5]])

    def test_permutation(self):
        g = [[0, 3], [1, 5], [2, 4]]
        self.assertEqual(c.columns([4, 3, 0, 5, 1, 2], g), [2, 1, 0])
        self.assertEqual(c.columns([5, 2, 1, 4, 0, 3], g), [2, 1, 0])

    def test_zero(self):
        self.assertEqual(c.signs(torch.tensor([[-2, 0, 1]])), [[-1, 1, 1]])
