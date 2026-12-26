"""AMBER hand checks on local corrections and replay invariants."""

import unittest

import rtm_repair_memodaydory_amber as a
import torch


def blank():
    return a.State(
        torch.zeros(2, 4, 3, 2),
        torch.zeros(2, 4, 3, 2),
        torch.zeros(2),
        torch.zeros(2, 2),
    )


class TestAmber(unittest.TestCase):
    def test_bit_and_device(self):
        rows = {
            name: target.tolist() for name, _, target in a.edits(torch.tensor([1, 79]))
        }
        self.assertEqual(rows["bit6"], [21, 59])
        self.assertEqual(rows["bit7"], [11, 69])
        self.assertEqual(rows["bit8"], [6, 74])
        self.assertEqual(rows["device"], [41, 39])

    def test_probe(self):
        rows = {
            name: target.tolist() for name, _, target in a.edits(torch.arange(40, 45))
        }
        self.assertEqual(rows["flip"], [40, 42, 41, 44, 43])
        self.assertEqual(rows["move"], [40, 43, 44, 41, 42])
        self.assertEqual(rows["move_flip"], [40, 44, 43, 42, 41])
        self.assertEqual(rows["delete"], [40] * 5)

    def test_isolation(self):
        old, clean = blank(), blank()
        clean.early[:, 2] = 1
        clean.late[1, 3] = 2
        clean.strength[:] = 3
        early, late, _ = a.patch(
            old, clean, 2, torch.tensor([True, True]), torch.tensor([False, True])
        )
        self.assertEqual(a.changes(old.early, early), 2)
        self.assertEqual(a.changes(old.late, late), 1)
        self.assertEqual(old.late.sum().item(), 0)

    def test_unrelated(self):
        old, clean = blank(), blank()
        clean.late[0, 2] = 1
        selected = torch.tensor([True, True])
        with self.assertRaises(ArithmeticError):
            a.patch(old, clean, None, selected, selected)

    def test_decisions(self):
        result = a.delta(torch.tensor([[0.5, 0.25]]), torch.tensor([[0.49, 0.375]]))
        self.assertEqual(result["scores"], [1, 1])
        self.assertEqual(result["cause"], [1, 0])
