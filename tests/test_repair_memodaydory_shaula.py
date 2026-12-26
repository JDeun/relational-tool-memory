import unittest

import rtm_repair_memodaydory_shaula as s
import torch


class TestShaula(unittest.TestCase):
    def test_flip(self):
        self.assertEqual(s.flip(torch.arange(5, 10)).tolist(), [5, 7, 6, 9, 8])

    def test_undo(self):
        for old, (new, back, again) in s.paths():
            self.assertEqual(back, old)
            self.assertEqual(new, again)

    def test_detect(self):
        with self.assertRaises(ArithmeticError):
            s.same(torch.tensor([0]), torch.tensor([1]))

    def test_empty(self):
        p = s.r.inputs(torch.tensor([5]), 0.5)
        self.assertEqual(p[:, 3:].sum().item(), 0)
