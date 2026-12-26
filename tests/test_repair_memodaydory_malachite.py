import unittest

import rtm_repair_memodaydory_malachite as m
import torch


class TestMalachite(unittest.TestCase):
    def test_copy(self):
        x = torch.tensor([[1, 1, -1, 1, 1, 0, 1.5]], dtype=m.l.DT)
        y = m.correct(x, torch.tensor([True]))
        self.assertEqual(y[0, 3:5].tolist(), [-1, -1])
        self.assertEqual(x[0, 3:5].tolist(), [1, 1])

    def test_single(self):
        x = torch.tensor(
            [[0, 1, -1, 1, 1, 0, 1.5], [1, 1, -1, 1, 1, 1, 2.5]], dtype=m.l.DT
        )
        mask = torch.tensor([True, False])
        y = m.correct(x, mask)
        self.assertEqual(y[0, 3:5].tolist(), [-1, 1])
        self.assertTrue(torch.equal(y[1], x[1]))
        self.assertTrue(torch.equal(m.correct(y, mask), x))

    def test_both_bases(self):
        y = m.decisions(
            torch.tensor([True, True, False]), torch.tensor([0.0, -1.0, 0.0])
        )
        self.assertEqual(y.tolist(), [[1, 1], [0, 0], [0, 1]])

    def test_indices(self):
        tree = ("R", ("F", 0, ("F", 0, 1)), 1)
        self.assertEqual(m.follow(tree, ("000", "010")), ("RF", 0))
        self.assertEqual(m.follow(tree, ("000", "110")), ("RFF", 1))

    def test_terminal(self):
        self.assertEqual(m.follow(1, ("", "")), ("", 1))

    def test_bad_control(self):
        with self.assertRaises(ValueError):
            m.follow(("X", 0, 1), ("000", "010"))
