"""SLATE hand checks on sequential innovations, row counting and token order."""

import unittest

import rtm_repair_memodaydory_slate as s
import torch


class TestSlate(unittest.TestCase):
    def test_two_innovations(self):
        state = torch.tensor([[[[2.0]]]])
        key = torch.ones(1, 2, 1, 1)
        value = torch.tensor([4.0, 10.0]).view_as(key)
        out = s.advance(state, torch.zeros(1, 1), torch.full((1, 2), 0.5), key, value)
        self.assertEqual(out.item(), 6.5)
        self.assertEqual(state.item(), 2)

    def test_decay_once(self):
        state = torch.ones(1, 1, 1, 1)
        key = torch.ones(1, 3, 1, 1)
        out = s.advance(state, torch.tensor([[0.5]]).log(), torch.zeros(1, 3), key, key)
        self.assertAlmostEqual(out.item(), 0.5)

    def test_threshold(self):
        x = torch.tensor([[s.TOL, 0.0], [-2 * s.TOL, 3 * s.TOL]], dtype=torch.float64)
        report = s.summarize(s.differences(x, x * 0))
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["max_abs"], 3 * s.TOL)

    def test_sequences(self):
        self.assertEqual(len(set(s.paths())), 32)
        self.assertEqual(list(s.paths())[-4:], [(5, 5), (5, 6), (6, 5), (6, 6)])

    def test_finite(self):
        with self.assertRaises(ArithmeticError):
            s.differences(torch.tensor([[float("nan")]]), torch.zeros(1, 1))
